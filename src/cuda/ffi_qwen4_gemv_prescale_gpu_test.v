// Qwen4 EXL3 Hadamard prescale (smem/const), inline suh dual AB,
// and dual pre-rotated z_r8 CUDA graph parity GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave192a_gpu_test.v
// =============================================================================

fn wave192a_f32_to_f16(v f32) u16 {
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

fn wave192a_f16_to_f32(h u16) f32 {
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

fn wave192a_is_nan_or_inf_f16(h u16) bool {
	return (h & 0x7c00) == 0x7c00
}

fn wave192a_poison_f16(d_ptr voidptr, elems int, stream Stream) {
	mut h := []u16{len: elems, init: u16(0x7e00)}
	assert memcpy_sync(d_ptr, h.data, u64(elems) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn test_gpu_wave192a_exl3_had_prescale_smem_and_graph_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	k_dim := i32(512)
	n_dim := i32(512)
	max_rows := 8

	x_bytes := u64(max_rows * int(k_dim)) * 2
	y_bytes := u64(max_rows * int(n_dim)) * 2
	suh_bytes := u64(k_dim) * 2
	svh_bytes := u64(n_dim) * 2
	w_f16_bytes := u64(int(k_dim) * int(n_dim)) * 2
	max_trellis_u32 := int(k_dim / 16) * int(n_dim / 16) * 8 * 4
	trellis_bytes := u64(max_trellis_u32) * 4

	d_x := malloc_device(x_bytes) or {
		assert false, '${err}'
		return
	}
	d_x_ref := malloc_device(x_bytes) or {
		assert false, '${err}'
		return
	}
	d_work := malloc_device(x_bytes) or {
		assert false, '${err}'
		return
	}
	d_suh := malloc_device(suh_bytes) or {
		assert false, '${err}'
		return
	}
	d_svh := malloc_device(svh_bytes) or {
		assert false, '${err}'
		return
	}
	d_trellis := malloc_device(trellis_bytes) or {
		assert false, '${err}'
		return
	}
	d_w_f16 := malloc_device(w_f16_bytes) or {
		assert false, '${err}'
		return
	}
	d_y := malloc_device(y_bytes) or {
		assert false, '${err}'
		return
	}
	d_y_ref := malloc_device(y_bytes) or {
		assert false, '${err}'
		return
	}
	d_y_graph := malloc_device(y_bytes) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_x)
		free_device(d_x_ref)
		free_device(d_work)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_trellis)
		free_device(d_w_f16)
		free_device(d_y)
		free_device(d_y_ref)
		free_device(d_y_graph)
	}

	mut h_suh := []u16{len: int(k_dim)}
	mut h_svh := []u16{len: int(n_dim)}
	for i in 0 .. int(k_dim) {
		h_suh[i] = wave192a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. int(n_dim) {
		h_svh[i] = wave192a_f32_to_f16(if (i % 3) == 0 { f32(-0.01) } else { f32(0.01) })
	}
	assert memcpy_sync(d_suh, h_suh.data, suh_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, svh_bytes, cuda_memcpy_host_to_device) == 0

	mut h_trellis := []u32{len: max_trellis_u32}
	mut seed := u32(0x9e3779b9)
	for i in 0 .. max_trellis_u32 {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}
	assert memcpy_sync(d_trellis, h_trellis.data, trellis_bytes, cuda_memcpy_host_to_device) == 0

	rows_list := [i32(1), 4, 8]
	bpw_list := [i32(2), 3, 4]
	cb_list := [i32(0), 1]

	for wide_act in [false, true] {
		scale_down := if wide_act { f32(1.0 / 16.0) } else { f32(1.0) }
		scale_up := if wide_act { f32(16.0) } else { f32(1.0) }

		for rows in rows_list {
			x_elems := int(rows) * int(k_dim)
			y_elems := int(rows) * int(n_dim)
			mut h_x := []u16{len: x_elems}
			mut h_x_ref := []u16{len: x_elems}
			for r in 0 .. int(rows) {
				for c in 0 .. int(k_dim) {
					mut v := f32(((r * 37 + c * 13) % 29) - 14) * f32(0.05)
					if wide_act && c == (r * 7) % int(k_dim) {
						v = if (r & 1) == 0 { f32(20000.0) } else { f32(-20000.0) }
					}
					h_x[r * int(k_dim) + c] = wave192a_f32_to_f16(v)
					h_x_ref[r * int(k_dim) + c] = wave192a_f32_to_f16(v * scale_down)
				}
			}
			assert memcpy_sync(d_x, h_x.data, u64(x_elems) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_x_ref, h_x_ref.data, u64(x_elems) * 2, cuda_memcpy_host_to_device) == 0

			for bpw in bpw_list {
				for cb in cb_list {
					// Law 33: poison scratch and outputs with FP16 quiet NaN
					wave192a_poison_f16(d_work, x_elems, stream)
					wave192a_poison_f16(d_y, y_elems, stream)
					wave192a_poison_f16(d_y_ref, y_elems, stream)
					wave192a_poison_f16(d_y_graph, y_elems, stream)

					// Reference via f16_scratch (scaled down by 1/16 on wide_act so ref cannot overflow)
					rc_ref := gemv_exl3_had_f16_scratch(d_x_ref, d_trellis, d_suh, d_svh,
						d_work, d_w_f16, d_y_ref, rows, k_dim, n_dim, bpw, cb, stream)
					assert rc_ref == 0, 'ref failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_ref}'
					assert stream_synchronize(stream) == 0

					// Re-poison work_x before eager DUT launch
					wave192a_poison_f16(d_work, x_elems, stream)
					rc_dut := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y, rows,
						k_dim, n_dim, bpw, cb, stream)
					assert rc_dut == 0, 'dut failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_dut}'
					assert stream_synchronize(stream) == 0

					mut h_y := []u16{len: y_elems}
					mut h_y_ref := []u16{len: y_elems}
					assert memcpy_sync(h_y.data, d_y, u64(y_elems) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(h_y_ref.data, d_y_ref, u64(y_elems) * 2, cuda_memcpy_device_to_host) == 0

					mut nan_inf := 0
					mut diff_sq := f64(0.0)
					mut ref_sq := f64(0.0)
					for i in 0 .. y_elems {
						if wave192a_is_nan_or_inf_f16(h_y[i]) {
							nan_inf++
						}
						a := f64(wave192a_f16_to_f32(h_y[i]))
						b := f64(wave192a_f16_to_f32(h_y_ref[i])) * f64(scale_up)
						d := a - b
						diff_sq += d * d
						ref_sq += b * b
					}
					assert nan_inf == 0, 'wide=${wide_act} rows=${rows} bpw=${bpw} cb=${cb}: nan_inf=${nan_inf}'
					rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
					assert rel_l2 < 1e-3, 'wide=${wide_act} rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2}'

					// CUDA graph capture + replay bit-exactness against eager output
					wave192a_poison_f16(d_work, x_elems, stream)
					wave192a_poison_f16(d_y_graph, y_elems, stream)
					assert stream_begin_capture(stream) == 0
					rc_cap := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y_graph,
						rows, k_dim, n_dim, bpw, cb, stream)
					assert rc_cap == 0, 'graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
					mut gr := Graph(unsafe { nil })
					mut ex := GraphExec(unsafe { nil })
					assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
					rc_gl := graph_launch(ex, stream)
					assert rc_gl == 0, 'graph launch failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_gl}'
					assert stream_synchronize(stream) == 0
					graph_destroy_pair(gr, ex)

					mut h_y_graph := []u16{len: y_elems}
					assert memcpy_sync(h_y_graph.data, d_y_graph, u64(y_elems) * 2, cuda_memcpy_device_to_host) == 0
					for i in 0 .. y_elems {
						assert h_y_graph[i] == h_y[i], 'graph mismatch wide=${wide_act} rows=${rows} bpw=${bpw} cb=${cb} idx=${i}: graph=${h_y_graph[i]} eager=${h_y[i]}'
					}
				}
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave196b_gpu_test.v
// =============================================================================

fn wave196b_f32_to_f16(v f32) u16 {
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

fn wave196b_f16_to_f32(h u16) f32 {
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

fn wave196b_is_nan_or_inf_f16(h u16) bool {
	return (h & 0x7c00) == 0x7c00
}

fn wave196b_poison_f16(d_ptr voidptr, elems int, stream Stream) {
	mut h := []u16{len: elems, init: u16(0x7e00)}
	assert memcpy_sync(d_ptr, h.data, u64(elems) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn test_gpu_wave196b_exl3_had_const_prescale_and_graph_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	k_dim := i32(512)
	n_dim := i32(512)
	max_rows := 8

	x_bytes := u64(max_rows * int(k_dim)) * 2
	y_bytes := u64(max_rows * int(n_dim)) * 2
	suh_bytes := u64(k_dim) * 2
	svh_bytes := u64(n_dim) * 2
	w_f16_bytes := u64(int(k_dim) * int(n_dim)) * 2
	max_trellis_u32 := int(k_dim / 16) * int(n_dim / 16) * 8 * 4
	trellis_bytes := u64(max_trellis_u32) * 4

	d_x := malloc_device(x_bytes) or {
		assert false, '${err}'
		return
	}
	d_x_ref := malloc_device(x_bytes) or {
		assert false, '${err}'
		return
	}
	d_work := malloc_device(x_bytes) or {
		assert false, '${err}'
		return
	}
	d_suh := malloc_device(suh_bytes) or {
		assert false, '${err}'
		return
	}
	d_svh := malloc_device(svh_bytes) or {
		assert false, '${err}'
		return
	}
	d_trellis := malloc_device(trellis_bytes) or {
		assert false, '${err}'
		return
	}
	d_w_f16 := malloc_device(w_f16_bytes) or {
		assert false, '${err}'
		return
	}
	d_y := malloc_device(y_bytes) or {
		assert false, '${err}'
		return
	}
	d_y_ref := malloc_device(y_bytes) or {
		assert false, '${err}'
		return
	}
	d_y_graph := malloc_device(y_bytes) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_x)
		free_device(d_x_ref)
		free_device(d_work)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_trellis)
		free_device(d_w_f16)
		free_device(d_y)
		free_device(d_y_ref)
		free_device(d_y_graph)
	}

	mut h_suh := []u16{len: int(k_dim)}
	mut h_svh := []u16{len: int(n_dim)}
	for i in 0 .. int(k_dim) {
		h_suh[i] = wave196b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. int(n_dim) {
		h_svh[i] = wave196b_f32_to_f16(if (i % 3) == 0 { f32(-0.01) } else { f32(0.01) })
	}
	assert memcpy_sync(d_suh, h_suh.data, suh_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, svh_bytes, cuda_memcpy_host_to_device) == 0

	mut h_trellis := []u32{len: max_trellis_u32}
	mut seed := u32(0x9e3779b9)
	for i in 0 .. max_trellis_u32 {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}
	assert memcpy_sync(d_trellis, h_trellis.data, trellis_bytes, cuda_memcpy_host_to_device) == 0

	rows_list := [i32(1), 4, 8]
	bpw_list := [i32(2), 3, 4]
	cb_list := [i32(0), 1]

	// Cover small activations (amax=0.05, proving no FP16 underflow) and wide activations (amax=20000.0).
	for wide_act in [false, true] {
		scale_down := if wide_act { f32(1.0 / 16.0) } else { f32(1.0) }
		scale_up := if wide_act { f32(16.0) } else { f32(1.0) }

		for rows in rows_list {
			x_elems := int(rows) * int(k_dim)
			y_elems := int(rows) * int(n_dim)
			mut h_x := []u16{len: x_elems}
			mut h_x_ref := []u16{len: x_elems}
			for r in 0 .. int(rows) {
				for c in 0 .. int(k_dim) {
					mut v := f32(((r * 37 + c * 13) % 21) - 10) * f32(0.005)
					if wide_act && c == (r * 7) % int(k_dim) {
						v = if (r & 1) == 0 { f32(20000.0) } else { f32(-20000.0) }
					}
					h_x[r * int(k_dim) + c] = wave196b_f32_to_f16(v)
					h_x_ref[r * int(k_dim) + c] = wave196b_f32_to_f16(v * scale_down)
				}
			}
			assert memcpy_sync(d_x, h_x.data, u64(x_elems) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_x_ref, h_x_ref.data, u64(x_elems) * 2, cuda_memcpy_host_to_device) == 0

			for bpw in bpw_list {
				for cb in cb_list {
					wave196b_poison_f16(d_work, x_elems, stream)
					wave196b_poison_f16(d_y, y_elems, stream)
					wave196b_poison_f16(d_y_ref, y_elems, stream)
					wave196b_poison_f16(d_y_graph, y_elems, stream)

					rc_ref := gemv_exl3_had_f16_scratch(d_x_ref, d_trellis, d_suh, d_svh,
						d_work, d_w_f16, d_y_ref, rows, k_dim, n_dim, bpw, cb, stream)
					assert rc_ref == 0, 'ref failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_ref}'
					assert stream_synchronize(stream) == 0

					wave196b_poison_f16(d_work, x_elems, stream)
					rc_dut := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y, rows,
						k_dim, n_dim, bpw, cb, stream)
					assert rc_dut == 0, 'dut failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_dut}'
					assert stream_synchronize(stream) == 0

					mut h_y := []u16{len: y_elems}
					mut h_y_ref := []u16{len: y_elems}
					assert memcpy_sync(h_y.data, d_y, u64(y_elems) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(h_y_ref.data, d_y_ref, u64(y_elems) * 2, cuda_memcpy_device_to_host) == 0

					mut nan_inf := 0
					mut diff_sq := f64(0.0)
					mut ref_sq := f64(0.0)
					for i in 0 .. y_elems {
						if wave196b_is_nan_or_inf_f16(h_y[i]) {
							nan_inf++
						}
						a := f64(wave196b_f16_to_f32(h_y[i]))
						b := f64(wave196b_f16_to_f32(h_y_ref[i])) * f64(scale_up)
						d := a - b
						diff_sq += d * d
						ref_sq += b * b
					}
					assert nan_inf == 0, 'wide=${wide_act} rows=${rows} bpw=${bpw} cb=${cb}: nan_inf=${nan_inf}'
					rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
					assert rel_l2 < 1e-3, 'wide=${wide_act} rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2}'

					wave196b_poison_f16(d_work, x_elems, stream)
					wave196b_poison_f16(d_y_graph, y_elems, stream)
					assert stream_begin_capture(stream) == 0
					rc_cap := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y_graph,
						rows, k_dim, n_dim, bpw, cb, stream)
					assert rc_cap == 0, 'graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
					mut gr := Graph(unsafe { nil })
					mut ex := GraphExec(unsafe { nil })
					assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
					rc_gl := graph_launch(ex, stream)
					assert rc_gl == 0, 'graph launch failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_gl}'
					assert stream_synchronize(stream) == 0
					graph_destroy_pair(gr, ex)

					mut h_y_graph := []u16{len: y_elems}
					assert memcpy_sync(h_y_graph.data, d_y_graph, u64(y_elems) * 2, cuda_memcpy_device_to_host) == 0
					mut mismatch := 0
					for i in 0 .. y_elems {
						if h_y_graph[i] != h_y[i] {
							mismatch++
						}
					}
					assert mismatch == 0, 'graph mismatch wide=${wide_act} rows=${rows} bpw=${bpw} cb=${cb}: ${mismatch}/${y_elems}'
				}
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave200b_gpu_test.v
// =============================================================================

fn wave200b_f32_to_f16(v f32) u16 {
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

fn wave200b_f16_to_f32(h u16) f32 {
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

fn wave200b_rel_l2(got []u16, want []u16) f64 {
	assert got.len == want.len
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. got.len {
		g := f64(wave200b_f16_to_f32(got[i]))
		w := f64(wave200b_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave200b non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave200b_poison_f16_outputs(
	d_ya voidptr, ea int,
	d_yb voidptr, eb int,
	d_yda voidptr, eda int,
	d_ydb voidptr, edb int,
	stream Stream
) {
	f16_qnan := u16(0x7e00)
	mut pa := []u16{len: ea, init: f16_qnan}
	mut pb := []u16{len: eb, init: f16_qnan}
	mut pda := []u16{len: eda, init: f16_qnan}
	mut pdb := []u16{len: edb, init: f16_qnan}
	assert memcpy_sync(d_ya, pa.data, u64(ea) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_yb, pb.data, u64(eb) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_yda, pda.data, u64(eda) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ydb, pdb.data, u64(edb) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn test_gpu_wave200b_gemv_exl3_had_dual_ab_inline_suh_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k := 512
	n_a := 512
	n_b := 256
	n_da := 32
	n_db := 32
	max_rows := 8
	max_bpw := 4

	max_ta_u32 := (k / 16) * (n_a / 16) * 8 * max_bpw
	max_tb_u32 := (k / 16) * (n_b / 16) * 8 * max_bpw

	mut h_x := []u16{len: max_rows * k}
	for i in 0 .. h_x.len {
		h_x[i] = wave200b_f32_to_f16(f32(((i * 29 + 7) % 101) - 50) * 0.02)
	}
	mut h_ta := []u32{len: max_ta_u32}
	for i in 0 .. h_ta.len {
		h_ta[i] = u32((u64(i) * 2654435761 + 0x13579BDF) & 0xFFFFFFFF)
	}
	mut h_tb := []u32{len: max_tb_u32}
	for i in 0 .. h_tb.len {
		h_tb[i] = u32((u64(i) * 2246822519 + 0x2468ACE0) & 0xFFFFFFFF)
	}
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		h_suh_a[i] = if (i & 1) == 0 { wave200b_f32_to_f16(1.0) } else { wave200b_f32_to_f16(-1.0) }
		h_suh_b[i] = if (i & 2) == 0 { wave200b_f32_to_f16(1.0) } else { wave200b_f32_to_f16(-1.0) }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		h_svh_a[i] = if (i & 1) == 0 { wave200b_f32_to_f16(0.5) } else { wave200b_f32_to_f16(-0.5) }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		h_svh_b[i] = if (i & 2) == 0 { wave200b_f32_to_f16(0.5) } else { wave200b_f32_to_f16(-0.5) }
	}
	mut h_wda := []u16{len: n_da * k}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wda.len {
		h_wda[i] = wave200b_f32_to_f16(f32(((i * 17 + 3) % 41) - 20) * 0.01)
		h_wdb[i] = wave200b_f32_to_f16(f32(((i * 19 + 5) % 41) - 20) * 0.01)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic('malloc_device d_x failed') }
	d_ta := malloc_device(u64(h_ta.len) * 4) or { panic('malloc_device d_ta failed') }
	d_tb := malloc_device(u64(h_tb.len) * 4) or { panic('malloc_device d_tb failed') }
	d_suh_a := malloc_device(u64(k) * 2) or { panic('malloc_device d_suh_a failed') }
	d_suh_b := malloc_device(u64(k) * 2) or { panic('malloc_device d_suh_b failed') }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic('malloc_device d_svh_a failed') }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic('malloc_device d_svh_b failed') }
	d_wda := malloc_device(u64(h_wda.len) * 2) or { panic('malloc_device d_wda failed') }
	d_wdb := malloc_device(u64(h_wdb.len) * 2) or { panic('malloc_device d_wdb failed') }
	d_work := malloc_device(u64(max_rows * k) * 2) or { panic('malloc_device d_work failed') }
	d_ya := malloc_device(u64(max_rows * n_a) * 2) or { panic('malloc_device d_ya failed') }
	d_yb := malloc_device(u64(max_rows * n_b) * 2) or { panic('malloc_device d_yb failed') }
	d_yda := malloc_device(u64(max_rows * n_da) * 2) or { panic('malloc_device d_yda failed') }
	d_ydb := malloc_device(u64(max_rows * n_db) * 2) or { panic('malloc_device d_ydb failed') }
	d_ref_ya := malloc_device(u64(max_rows * n_a) * 2) or { panic('malloc_device d_ref_ya failed') }
	d_ref_yb := malloc_device(u64(max_rows * n_b) * 2) or { panic('malloc_device d_ref_yb failed') }
	d_ref_yda := malloc_device(u64(max_rows * n_da) * 2) or { panic('malloc_device d_ref_yda failed') }
	d_ref_ydb := malloc_device(u64(max_rows * n_db) * 2) or { panic('malloc_device d_ref_ydb failed') }
	defer {
		free_device(d_x)
		free_device(d_ta)
		free_device(d_tb)
		free_device(d_suh_a)
		free_device(d_suh_b)
		free_device(d_svh_a)
		free_device(d_svh_b)
		free_device(d_wda)
		free_device(d_wdb)
		free_device(d_work)
		free_device(d_ya)
		free_device(d_yb)
		free_device(d_yda)
		free_device(d_ydb)
		free_device(d_ref_ya)
		free_device(d_ref_yb)
		free_device(d_ref_yda)
		free_device(d_ref_ydb)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_a, h_suh_a.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_b, h_suh_b.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device) == 0

	for bpw in [2, 3, 4] {
		for cb in [0, 1] {
			for rows in [1, 4, 8] {
				ea := rows * n_a
				eb := rows * n_b
				eda := rows * n_da
				edb := rows * n_db

				// 1. Reference outputs via separate EXL3 + dense_dual kernels.
				assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows),
					i32(k), i32(n_a), i32(bpw), i32(cb), stream) == 0
				assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, i32(rows),
					i32(k), i32(n_b), i32(bpw), i32(cb), stream) == 0
				assert gemv_dense_dual(d_x, d_wda, d_ref_yda, i32(n_da), d_wdb, d_ref_ydb,
					i32(n_db), i32(rows), i32(k), stream) == 0
				assert stream_synchronize(stream) == 0

				mut ref_ya := []u16{len: ea}
				mut ref_yb := []u16{len: eb}
				mut ref_yda := []u16{len: eda}
				mut ref_ydb := []u16{len: edb}
				assert memcpy_sync(ref_ya.data, d_ref_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_yb.data, d_ref_yb, u64(eb) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_yda.data, d_ref_yda, u64(eda) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_ydb.data, d_ref_ydb, u64(edb) * 2, cuda_memcpy_device_to_host) == 0

				// 2. Eager launch with Law 33 FP16 qNaN poisoning.
				wave200b_poison_f16_outputs(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb, stream)
				rc := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da),
					d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
				assert rc == 0, 'wave200b eager gemv_exl3_had_dual_ab failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_ya := []u16{len: ea}
				mut eager_yb := []u16{len: eb}
				mut eager_yda := []u16{len: eda}
				mut eager_ydb := []u16{len: edb}
				assert memcpy_sync(eager_ya.data, d_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yb.data, d_yb, u64(eb) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yda.data, d_yda, u64(eda) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_ydb.data, d_ydb, u64(edb) * 2, cuda_memcpy_device_to_host) == 0

				err_ya := wave200b_rel_l2(eager_ya, ref_ya)
				err_yb := wave200b_rel_l2(eager_yb, ref_yb)
				err_yda := wave200b_rel_l2(eager_yda, ref_yda)
				err_ydb := wave200b_rel_l2(eager_ydb, ref_ydb)
				assert err_ya < 1e-3, 'wave200b ya rel_l2=${err_ya} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
				assert err_yb < 1e-3, 'wave200b yb rel_l2=${err_yb} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
				assert err_yda < 1e-3, 'wave200b yda rel_l2=${err_yda} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
				assert err_ydb < 1e-3, 'wave200b ydb rel_l2=${err_ydb} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'

				// 3. CUDA graph capture + 3 consecutive bit-exact replays with re-poisoning.
				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a),
					i32(bpw), d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda,
					i32(n_da), d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
				assert rc_cap == 0, 'wave200b graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := voidptr(unsafe { nil })
				mut ex := voidptr(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

				mut rep_ya := []u16{len: ea}
				mut rep_yb := []u16{len: eb}
				mut rep_yda := []u16{len: eda}
				mut rep_ydb := []u16{len: edb}
				for rep in 0 .. 3 {
					wave200b_poison_f16_outputs(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb, stream)
					assert graph_launch(ex, stream) == 0, 'wave200b graph_launch failed rows=${rows} bpw=${bpw} cb=${cb} rep=${rep}'
					assert stream_synchronize(stream) == 0, 'wave200b graph sync failed rows=${rows} bpw=${bpw} cb=${cb} rep=${rep}'
					assert memcpy_sync(rep_ya.data, d_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yb.data, d_yb, u64(eb) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yda.data, d_yda, u64(eda) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_ydb.data, d_ydb, u64(edb) * 2, cuda_memcpy_device_to_host) == 0

					for i in 0 .. ea {
						assert rep_ya[i] == eager_ya[i], 'wave200b ya replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. eb {
						assert rep_yb[i] == eager_yb[i], 'wave200b yb replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. eda {
						assert rep_yda[i] == eager_yda[i], 'wave200b yda replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. edb {
						assert rep_ydb[i] == eager_ydb[i], 'wave200b ydb replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave203b_gpu_test.v
// =============================================================================

fn w203b_f32_to_f16(v f32) u16 {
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

fn w203b_f16_to_f32(h u16) f32 {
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

fn test_wave203b_exl3_dual_prerot_and_z_r8_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	max_rows := 8
	k_dim := 512
	n_a := 512
	n_b := 512
	max_bpw := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	mut h_x := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.019 + f64(r) * 0.37 + 0.13) * 0.04)
			h_x[r * k_dim + d] = w203b_f32_to_f16(v)
		}
	}

	mut h_suh_a := []u16{len: k_dim}
	mut h_suh_b := []u16{len: k_dim}
	mut h_svh_a := []u16{len: n_a}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. k_dim {
		h_suh_a[i] = w203b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_suh_b[i] = w203b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n_a {
		h_svh_a[i] = w203b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n_b {
		h_svh_b[i] = w203b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_u32_a := (k_dim / 16) * (n_a / 16) * (8 * max_bpw)
	max_u32_b := (k_dim / 16) * (n_b / 16) * (8 * max_bpw)
	mut h_trellis_a := []u32{len: max_u32_a}
	mut h_trellis_b := []u32{len: max_u32_b}
	mut seed := u32(0x203B0001)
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

	for rows in [1, 2, 4, 8] {
		out_a_n := rows * n_a
		out_b_n := rows * n_b
		mut h_poison_a := []u16{len: out_a_n + canary_n, init: nan_h}
		mut h_poison_b := []u16{len: out_b_n + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_poison_a[out_a_n + c] = canary_h
			h_poison_b[out_b_n + c] = canary_h
		}

		for bpw in [2, 3, 4] {
			for cb in [0, 1] {
				// 1. Reference runs: independent gemv_exl3_had calls for A and B
				assert memcpy_sync(d_ref_ya, h_poison_a.data, u64(h_poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_ref_yb, h_poison_b.data, u64(h_poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
				rc_ref_a := gemv_exl3_had(d_x, d_trellis_a, d_suh_a, d_svh_a, d_work_x, d_ref_ya,
					i32(rows), i32(k_dim), i32(n_a), i32(bpw), i32(cb), stream)
				assert rc_ref_a == 0, 'wave203b ref_a failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_ref_a}'
				rc_ref_b := gemv_exl3_had(d_x, d_trellis_b, d_suh_b, d_svh_b, d_work_x, d_ref_yb,
					i32(rows), i32(k_dim), i32(n_b), i32(bpw), i32(cb), stream)
				assert rc_ref_b == 0, 'wave203b ref_b failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_ref_b}'
				assert stream_synchronize(stream) == 0

				mut ref_ya := []u16{len: out_a_n + canary_n}
				mut ref_yb := []u16{len: out_b_n + canary_n}
				assert memcpy_sync(ref_ya.data, d_ref_ya, u64(ref_ya.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_yb.data, d_ref_yb, u64(ref_yb.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert ref_ya[out_a_n + c] == canary_h, 'wave203b ref_ya canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					assert ref_yb[out_b_n + c] == canary_h, 'wave203b ref_yb canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}

				// 2. Eager dual run with Law 33 NaN poisoning
				assert memcpy_sync(d_ya, h_poison_a.data, u64(h_poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_yb, h_poison_b.data, u64(h_poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
				rc_dual := gemv_exl3_had_dual(d_x,
					d_trellis_a, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_trellis_b, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw),
					i32(rows), i32(k_dim), i32(cb), stream)
				assert rc_dual == 0, 'wave203b dual failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_dual}'
				assert stream_synchronize(stream) == 0

				mut eager_ya := []u16{len: out_a_n + canary_n}
				mut eager_yb := []u16{len: out_b_n + canary_n}
				assert memcpy_sync(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_ya[out_a_n + c] == canary_h, 'wave203b eager_ya canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					assert eager_yb[out_b_n + c] == canary_h, 'wave203b eager_yb canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}

				// Parity check for Y_a and Y_b (rel_l2 < 1e-3)
				mut err_sq_a := f64(0)
				mut ref_sq_a := f64(0)
				mut nonzero_a := 0
				for i in 0 .. out_a_n {
					a := f64(w203b_f16_to_f32(eager_ya[i]))
					b := f64(w203b_f16_to_f32(ref_ya[i]))
					assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave203b non-finite ya rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(a) > 1e-6 {
						nonzero_a++
					}
					diff := a - b
					err_sq_a += diff * diff
					ref_sq_a += b * b
				}
				assert nonzero_a > out_a_n / 2, 'wave203b ya mostly zero rows=${rows} bpw=${bpw} cb=${cb}: nonzero=${nonzero_a}'
				rel_l2_a := math.sqrt(err_sq_a) / (math.sqrt(ref_sq_a) + 1e-12)
				assert rel_l2_a < 1e-3, 'wave203b ya parity failed rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2_a} >= 1e-3'

				mut err_sq_b := f64(0)
				mut ref_sq_b := f64(0)
				mut nonzero_b := 0
				for i in 0 .. out_b_n {
					a := f64(w203b_f16_to_f32(eager_yb[i]))
					b := f64(w203b_f16_to_f32(ref_yb[i]))
					assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave203b non-finite yb rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(a) > 1e-6 {
						nonzero_b++
					}
					diff := a - b
					err_sq_b += diff * diff
					ref_sq_b += b * b
				}
				assert nonzero_b > out_b_n / 2, 'wave203b yb mostly zero rows=${rows} bpw=${bpw} cb=${cb}: nonzero=${nonzero_b}'
				rel_l2_b := math.sqrt(err_sq_b) / (math.sqrt(ref_sq_b) + 1e-12)
				assert rel_l2_b < 1e-3, 'wave203b yb parity failed rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2_b} >= 1e-3'

				// 3. 3 consecutive CUDA-graph replays asserting bit-exactness with eager output
				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had_dual(d_x,
					d_trellis_a, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_trellis_b, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw),
					i32(rows), i32(k_dim), i32(cb), stream)
				assert rc_cap == 0, 'wave203b graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
				for rep in 0 .. 3 {
					assert memcpy_sync(d_ya, h_poison_a.data, u64(h_poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
					assert memcpy_sync(d_yb, h_poison_b.data, u64(h_poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
					assert graph_launch(ex, stream) == 0
					assert stream_synchronize(stream) == 0
					mut g_ya := []u16{len: out_a_n + canary_n}
					mut g_yb := []u16{len: out_b_n + canary_n}
					assert memcpy_sync(g_ya.data, d_ya, u64(g_ya.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(g_yb.data, d_yb, u64(g_yb.len) * 2, cuda_memcpy_device_to_host) == 0
					for c in 0 .. canary_n {
						assert g_ya[out_a_n + c] == canary_h, 'wave203b graph ya canary corrupted rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
						assert g_yb[out_b_n + c] == canary_h, 'wave203b graph yb canary corrupted rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
					}
					for i in 0 .. out_a_n {
						assert g_ya[i] == eager_ya[i], 'wave203b graph ya mismatch rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. out_b_n {
						assert g_yb[i] == eager_yb[i], 'wave203b graph yb mismatch rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}
