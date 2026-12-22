// Qwen4 dual AB multi-row split-K, GDN projection c1 dual AB,
// and uint4 EXL3 Hadamard/dual AB parity GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave220a_gpu_test.v
// =============================================================================

fn wave220a_f32_to_f16(v f32) u16 {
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

fn wave220a_f16_to_f32(h u16) f32 {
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

fn wave220a_rel_l2_f16(got []u16, want []u16, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(wave220a_f16_to_f32(got[i]))
		w := f64(wave220a_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave220a non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave220a_rel_l2_f32(got []u16, want []f32, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(wave220a_f16_to_f32(got[i]))
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave220a non-finite dense output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave220a_cpu_dense_ref(h_x []u16, h_w []u16, rows int, k int, n_out int) []f32 {
	mut out := []f32{len: rows * n_out}
	for r in 0 .. rows {
		for col in 0 .. n_out {
			mut acc := f32(0.0)
			for j in 0 .. k {
				xv := wave220a_f16_to_f32(h_x[r * k + j])
				wv := wave220a_f16_to_f32(h_w[col * k + j])
				acc += xv * wv
			}
			out[r * n_out + col] = acc
		}
	}
	return out
}

fn wave220a_poison_with_canaries(
	d_ya voidptr, ea int,
	d_yb voidptr, eb int,
	d_yda voidptr, eda int,
	d_ydb voidptr, edb int,
	canary_n int,
	canary_h u16,
	stream Stream,
) {
	f16_qnan := u16(0x7e00)
	mut pa := []u16{len: ea + canary_n, init: f16_qnan}
	mut pb := []u16{len: eb + canary_n, init: f16_qnan}
	mut pda := []u16{len: eda + canary_n, init: f16_qnan}
	mut pdb := []u16{len: edb + canary_n, init: f16_qnan}
	for i in 0 .. canary_n {
		pa[ea + i] = canary_h
		pb[eb + i] = canary_h
		pda[eda + i] = canary_h
		pdb[edb + i] = canary_h
	}
	assert memcpy_async(d_ya, pa.data, u64(pa.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_yb, pb.data, u64(pb.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_yda, pda.data, u64(pda.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ydb, pdb.data, u64(pdb.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn wave220a_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave220a ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn test_gpu_wave220a_dual_ab_multirow_splitk() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k := 512
	n_a := 8192
	n_b := 8192
	n_da := 32
	n_db := 32
	max_rows := 8
	bpw := 4
	cb := 0
	canary_n := 64
	canary_h := u16(0xCAFE)

	ta_u32 := (k / 16) * (n_a / 16) * 8 * bpw
	tb_u32 := (k / 16) * (n_b / 16) * 8 * bpw

	mut h_x := []u16{len: max_rows * k}
	for i in 0 .. h_x.len {
		h_x[i] = wave220a_f32_to_f16(f32(((i * 31 + 11) % 97) - 48) * 0.02)
	}
	mut h_ta := []u32{len: ta_u32}
	for i in 0 .. h_ta.len {
		h_ta[i] = u32((u64(i) * 2654435761 + 0x220A0001) & 0xFFFFFFFF)
	}
	mut h_tb := []u32{len: tb_u32}
	for i in 0 .. h_tb.len {
		h_tb[i] = u32((u64(i) * 2246822519 + 0x220A0002) & 0xFFFFFFFF)
	}
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		h_suh_a[i] = if (i & 1) == 0 { wave220a_f32_to_f16(1.0) } else { wave220a_f32_to_f16(-1.0) }
		h_suh_b[i] = if (i & 2) == 0 { wave220a_f32_to_f16(1.0) } else { wave220a_f32_to_f16(-1.0) }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		h_svh_a[i] = if (i & 1) == 0 { wave220a_f32_to_f16(0.5) } else { wave220a_f32_to_f16(-0.5) }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		h_svh_b[i] = if (i & 2) == 0 { wave220a_f32_to_f16(0.5) } else { wave220a_f32_to_f16(-0.5) }
	}
	mut h_wda := []u16{len: n_da * k}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wda.len {
		h_wda[i] = wave220a_f32_to_f16(f32(((i * 17 + 3) % 41) - 20) * 0.01)
		h_wdb[i] = wave220a_f32_to_f16(f32(((i * 19 + 5) % 41) - 20) * 0.01)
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
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic('malloc_device d_ya failed') }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic('malloc_device d_yb failed') }
	d_yda := malloc_device(u64(max_rows * n_da + canary_n) * 2) or { panic('malloc_device d_yda failed') }
	d_ydb := malloc_device(u64(max_rows * n_db + canary_n) * 2) or { panic('malloc_device d_ydb failed') }
	d_ref_ya := malloc_device(u64(max_rows * n_a) * 2) or { panic('malloc_device d_ref_ya failed') }
	d_ref_yb := malloc_device(u64(max_rows * n_b) * 2) or { panic('malloc_device d_ref_yb failed') }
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
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_a, h_suh_a.data, u64(k) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_b, h_suh_b.data, u64(k) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	for rows in [4, 8] {
		ea := rows * n_a
		eb := rows * n_b
		eda := rows * n_da
		edb := rows * n_db

		assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows),
			i32(k), i32(n_a), i32(bpw), i32(cb), stream) == 0
		assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, i32(rows),
			i32(k), i32(n_b), i32(bpw), i32(cb), stream) == 0
		mut ref_ya := []u16{len: ea}
		mut ref_yb := []u16{len: eb}
		assert memcpy_async(ref_ya.data, d_ref_ya, u64(ea) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(ref_yb.data, d_ref_yb, u64(eb) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0

		cpu_yda := wave220a_cpu_dense_ref(h_x, h_wda, rows, k, n_da)
		cpu_ydb := wave220a_cpu_dense_ref(h_x, h_wdb, rows, k, n_db)

		wave220a_poison_with_canaries(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb, canary_n,
			canary_h, stream)
		rc := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
			d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da),
			d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
		assert rc == 0, 'wave220a eager gemv_exl3_had_dual_ab failed rows=${rows}: rc=${rc}'

		mut eager_ya := []u16{len: ea + canary_n}
		mut eager_yb := []u16{len: eb + canary_n}
		mut eager_yda := []u16{len: eda + canary_n}
		mut eager_ydb := []u16{len: edb + canary_n}
		assert memcpy_async(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(eager_yda.data, d_yda, u64(eager_yda.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(eager_ydb.data, d_ydb, u64(eager_ydb.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0

		wave220a_check_canaries(eager_ya, ea, canary_n, canary_h, 'eager_ya')
		wave220a_check_canaries(eager_yb, eb, canary_n, canary_h, 'eager_yb')
		wave220a_check_canaries(eager_yda, eda, canary_n, canary_h, 'eager_yda')
		wave220a_check_canaries(eager_ydb, edb, canary_n, canary_h, 'eager_ydb')

		err_ya := wave220a_rel_l2_f16(eager_ya, ref_ya, ea)
		err_yb := wave220a_rel_l2_f16(eager_yb, ref_yb, eb)
		err_yda := wave220a_rel_l2_f32(eager_yda, cpu_yda, eda)
		err_ydb := wave220a_rel_l2_f32(eager_ydb, cpu_ydb, edb)
		assert err_ya < 1e-3, 'wave220a ya rel_l2=${err_ya} >= 1e-3 rows=${rows}'
		assert err_yb < 1e-3, 'wave220a yb rel_l2=${err_yb} >= 1e-3 rows=${rows}'
		assert err_yda < 1e-3, 'wave220a yda rel_l2=${err_yda} >= 1e-3 rows=${rows}'
		assert err_ydb < 1e-3, 'wave220a ydb rel_l2=${err_ydb} >= 1e-3 rows=${rows}'

		assert stream_begin_capture(stream) == 0
		rc_cap := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
			d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da),
			d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
		assert rc_cap == 0, 'wave220a graph capture failed rows=${rows}: rc=${rc_cap}'
		mut gr := voidptr(unsafe { nil })
		mut ex := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		mut rep_ya := []u16{len: ea + canary_n}
		mut rep_yb := []u16{len: eb + canary_n}
		mut rep_yda := []u16{len: eda + canary_n}
		mut rep_ydb := []u16{len: edb + canary_n}
		for rep in 0 .. 10 {
			wave220a_poison_with_canaries(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb, canary_n,
				canary_h, stream)
			assert graph_launch(ex, stream) == 0, 'wave220a graph_launch failed rows=${rows} rep=${rep}'
			assert memcpy_async(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(rep_yda.data, d_yda, u64(rep_yda.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(rep_ydb.data, d_ydb, u64(rep_ydb.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			wave220a_check_canaries(rep_ya, ea, canary_n, canary_h, 'rep_ya')
			wave220a_check_canaries(rep_yb, eb, canary_n, canary_h, 'rep_yb')
			wave220a_check_canaries(rep_yda, eda, canary_n, canary_h, 'rep_yda')
			wave220a_check_canaries(rep_ydb, edb, canary_n, canary_h, 'rep_ydb')

			for i in 0 .. ea {
				assert rep_ya[i] == eager_ya[i], 'wave220a ya replay bit drift rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. eb {
				assert rep_yb[i] == eager_yb[i], 'wave220a yb replay bit drift rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. eda {
				assert rep_yda[i] == eager_yda[i], 'wave220a yda replay bit drift rows=${rows} rep=${rep} i=${i}'
			}
			for i in 0 .. edb {
				assert rep_ydb[i] == eager_ydb[i], 'wave220a ydb replay bit drift rows=${rows} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr, ex)
	}
}

// =============================================================================
// Source section: ffi_wave223a_gpu_test.v
// =============================================================================

fn w223a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w223a_f16_to_f32(h u16) f32 {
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

fn w223a_rel_l2_f16(got []u16, want []u16, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w223a_f16_to_f32(got[i]))
		w := f64(w223a_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave223a ${label} non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w223a_rel_l2_f32(got []u16, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w223a_f16_to_f32(got[i]))
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave223a ${label} non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w223a_cpu_dense_ref(h_x []u16, h_w []u16, rows int, k int, n int) []f32 {
	mut out := []f32{len: rows * n}
	for r in 0 .. rows {
		for col in 0 .. n {
			mut acc := f32(0.0)
			for j in 0 .. k {
				acc += w223a_f16_to_f32(h_x[r * k + j]) * w223a_f16_to_f32(h_w[col * k + j])
			}
			out[r * n + col] = acc
		}
	}
	return out
}

fn w223a_poison_buf_async(d_ptr voidptr, n int, canary_n int, canary_h u16, stream voidptr) {
	f16_qnan := u16(0x7E00)
	mut p := []u16{len: n + canary_n, init: f16_qnan}
	for i in 0 .. canary_n {
		p[n + i] = canary_h
	}
	assert memcpy_async(d_ptr, p.data, u64(p.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn w223a_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave223a ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn w223a_run_case(bpw int, cb int, seed_init u32) {
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	rows := 1
	k := 2048
	n_a := 4096
	n_b := 2048
	n_da := 32
	n_db := 32
	canary_n := 64
	canary_h := u16(0xCAFE)

	mut seed := seed_init
	mut h_x := []u16{len: rows * k}
	for i in 0 .. h_x.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_x[i] = w223a_f32_to_f16(val)
	}

	ta_u32 := (k / 16) * (n_a / 16) * bpw * 8
	tb_u32 := (k / 16) * (n_b / 16) * bpw * 8
	mut h_ta := []u32{len: ta_u32}
	for i in 0 .. h_ta.len {
		seed = seed * 1664525 + 1013904223
		h_ta[i] = seed
	}
	mut h_tb := []u32{len: tb_u32}
	for i in 0 .. h_tb.len {
		seed = seed * 1664525 + 1013904223
		h_tb[i] = seed
	}

	pos_one := w223a_f32_to_f16(1.0)
	neg_one := w223a_f32_to_f16(-1.0)
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		seed = seed * 1664525 + 1013904223
		h_suh_a[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
		seed = seed * 1664525 + 1013904223
		h_suh_b[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		seed = seed * 1664525 + 1013904223
		h_svh_a[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		seed = seed * 1664525 + 1013904223
		h_svh_b[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_wda := []u16{len: n_da * k}
	for i in 0 .. h_wda.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_wda[i] = w223a_f32_to_f16(val)
	}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wdb.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_wdb[i] = w223a_f32_to_f16(val)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ta := malloc_device(u64(h_ta.len) * 4) or { panic(err) }
	d_tb := malloc_device(u64(h_tb.len) * 4) or { panic(err) }
	d_suh_a := malloc_device(u64(k) * 2) or { panic(err) }
	d_suh_b := malloc_device(u64(k) * 2) or { panic(err) }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic(err) }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic(err) }
	d_wda := malloc_device(u64(h_wda.len) * 2) or { panic(err) }
	d_wdb := malloc_device(u64(h_wdb.len) * 2) or { panic(err) }
	d_work := malloc_device(u64(rows * k) * 2) or { panic(err) }
	d_ref_ya := malloc_device(u64(rows * n_a) * 2) or { panic(err) }
	d_ref_yb := malloc_device(u64(rows * n_b) * 2) or { panic(err) }
	d_ya := malloc_device(u64(rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(rows * n_b + canary_n) * 2) or { panic(err) }
	d_yda := malloc_device(u64(rows * n_da + canary_n) * 2) or { panic(err) }
	d_ydb := malloc_device(u64(rows * n_db + canary_n) * 2) or { panic(err) }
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
		free_device(d_ref_ya)
		free_device(d_ref_yb)
		free_device(d_ya)
		free_device(d_yb)
		free_device(d_yda)
		free_device(d_ydb)
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_a, h_suh_a.data, u64(k) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_b, h_suh_b.data, u64(k) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows), i32(k),
		i32(n_a), i32(bpw), i32(cb), stream) == 0
	assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, i32(rows), i32(k),
		i32(n_b), i32(bpw), i32(cb), stream) == 0

	mut ref_ya := []u16{len: rows * n_a}
	mut ref_yb := []u16{len: rows * n_b}
	assert memcpy_async(ref_ya.data, d_ref_ya, u64(ref_ya.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(ref_yb.data, d_ref_yb, u64(ref_yb.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert stream_synchronize(stream) == 0

	cpu_yda := w223a_cpu_dense_ref(h_x, h_wda, rows, k, n_da)
	cpu_ydb := w223a_cpu_dense_ref(h_x, h_wdb, rows, k, n_db)

	w223a_poison_buf_async(d_ya, rows * n_a, canary_n, canary_h, stream)
	w223a_poison_buf_async(d_yb, rows * n_b, canary_n, canary_h, stream)
	w223a_poison_buf_async(d_yda, rows * n_da, canary_n, canary_h, stream)
	w223a_poison_buf_async(d_ydb, rows * n_db, canary_n, canary_h, stream)

	rc := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw), d_tb,
		d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da), d_wdb, d_ydb,
		i32(n_db), i32(rows), i32(k), i32(cb), stream)
	assert rc == 0, 'wave223a eager gemv_exl3_had_dual_ab failed bpw=${bpw} cb=${cb}: rc=${rc}'

	mut eager_ya := []u16{len: rows * n_a + canary_n}
	mut eager_yb := []u16{len: rows * n_b + canary_n}
	mut eager_yda := []u16{len: rows * n_da + canary_n}
	mut eager_ydb := []u16{len: rows * n_db + canary_n}
	assert memcpy_async(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_yda.data, d_yda, u64(eager_yda.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_ydb.data, d_ydb, u64(eager_ydb.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert stream_synchronize(stream) == 0

	w223a_check_canaries(eager_ya, rows * n_a, canary_n, canary_h, 'eager_ya')
	w223a_check_canaries(eager_yb, rows * n_b, canary_n, canary_h, 'eager_yb')
	w223a_check_canaries(eager_yda, rows * n_da, canary_n, canary_h, 'eager_yda')
	w223a_check_canaries(eager_ydb, rows * n_db, canary_n, canary_h, 'eager_ydb')

	err_ya := w223a_rel_l2_f16(eager_ya, ref_ya, rows * n_a, 'eager_ya')
	err_yb := w223a_rel_l2_f16(eager_yb, ref_yb, rows * n_b, 'eager_yb')
	err_yda := w223a_rel_l2_f32(eager_yda, cpu_yda, rows * n_da, 'eager_yda')
	err_ydb := w223a_rel_l2_f32(eager_ydb, cpu_ydb, rows * n_db, 'eager_ydb')
	assert err_ya < 1e-3, 'wave223a ya rel_l2=${err_ya} >= 1e-3 bpw=${bpw} cb=${cb}'
	assert err_yb < 1e-3, 'wave223a yb rel_l2=${err_yb} >= 1e-3 bpw=${bpw} cb=${cb}'
	assert err_yda < 1e-3, 'wave223a yda rel_l2=${err_yda} >= 1e-3 bpw=${bpw} cb=${cb}'
	assert err_ydb < 1e-3, 'wave223a ydb rel_l2=${err_ydb} >= 1e-3 bpw=${bpw} cb=${cb}'

	assert stream_begin_capture(stream) == 0
	rc_cap := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw), d_tb,
		d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da), d_wdb, d_ydb,
		i32(n_db), i32(rows), i32(k), i32(cb), stream)
	assert rc_cap == 0, 'wave223a graph capture failed bpw=${bpw} cb=${cb}: rc=${rc_cap}'
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	mut rep_ya := []u16{len: rows * n_a + canary_n}
	mut rep_yb := []u16{len: rows * n_b + canary_n}
	mut rep_yda := []u16{len: rows * n_da + canary_n}
	mut rep_ydb := []u16{len: rows * n_db + canary_n}
	for rep in 0 .. 10 {
		w223a_poison_buf_async(d_ya, rows * n_a, canary_n, canary_h, stream)
		w223a_poison_buf_async(d_yb, rows * n_b, canary_n, canary_h, stream)
		w223a_poison_buf_async(d_yda, rows * n_da, canary_n, canary_h, stream)
		w223a_poison_buf_async(d_ydb, rows * n_db, canary_n, canary_h, stream)

		assert graph_launch(ex, stream) == 0, 'wave223a graph_launch failed bpw=${bpw} cb=${cb} rep=${rep}'
		assert memcpy_async(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_yda.data, d_yda, u64(rep_yda.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_ydb.data, d_ydb, u64(rep_ydb.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0

		w223a_check_canaries(rep_ya, rows * n_a, canary_n, canary_h, 'rep_ya')
		w223a_check_canaries(rep_yb, rows * n_b, canary_n, canary_h, 'rep_yb')
		w223a_check_canaries(rep_yda, rows * n_da, canary_n, canary_h, 'rep_yda')
		w223a_check_canaries(rep_ydb, rows * n_db, canary_n, canary_h, 'rep_ydb')

		for i in 0 .. rows * n_a {
			assert rep_ya[i] == eager_ya[i], 'wave223a ya replay bit drift bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
		for i in 0 .. rows * n_b {
			assert rep_yb[i] == eager_yb[i], 'wave223a yb replay bit drift bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
		for i in 0 .. rows * n_da {
			assert rep_yda[i] == eager_yda[i], 'wave223a yda replay bit drift bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
		for i in 0 .. rows * n_db {
			assert rep_ydb[i] == eager_ydb[i], 'wave223a ydb replay bit drift bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
	}
}

fn test_gpu_wave223a_gdn_proj_c1_dual_ab_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut seed := u32(0x223A0001)
	for bpw in [3, 4] {
		for cb in [0, 1, 2] {
			w223a_run_case(bpw, cb, seed)
			seed += 0x10001
		}
	}
}

// =============================================================================
// Source section: ffi_wave233a_gpu_test.v
// =============================================================================

fn w233a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w233a_f16_to_f32(h u16) f32 {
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

fn w233a_rel_l2_f16(got []u16, want []u16, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w233a_f16_to_f32(got[i]))
		w := f64(w233a_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave233a ${label} non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w233a_rel_l2_f32(got []u16, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w233a_f16_to_f32(got[i]))
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave233a ${label} non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn w233a_cpu_dense_ref(h_x []u16, h_w []u16, rows int, k int, n int) []f32 {
	mut out := []f32{len: rows * n}
	for r in 0 .. rows {
		for col in 0 .. n {
			mut acc := f32(0.0)
			for j in 0 .. k {
				acc += w233a_f16_to_f32(h_x[r * k + j]) * w233a_f16_to_f32(h_w[col * k + j])
			}
			out[r * n + col] = acc
		}
	}
	return out
}

fn w233a_poison_buf_async(d_ptr voidptr, n int, canary_n int, canary_h u16, stream voidptr) {
	f16_qnan := u16(0x7E00)
	mut p := []u16{len: n + canary_n, init: f16_qnan}
	for i in 0 .. canary_n {
		p[n + i] = canary_h
	}
	assert memcpy_async(d_ptr, p.data, u64(p.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn w233a_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave233a ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn w233a_run_case(rows int, bpw int, cb int, seed_init u32) {
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k := 2048
	n_a := 1024
	n_b := 1024
	n_da := 32
	n_db := 32
	canary_n := 64
	canary_h := u16(0xCAFE)

	mut seed := seed_init
	mut h_x := []u16{len: rows * k}
	for i in 0 .. h_x.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_x[i] = w233a_f32_to_f16(val)
	}

	ta_u32 := (k / 16) * (n_a / 16) * bpw * 8
	tb_u32 := (k / 16) * (n_b / 16) * bpw * 8
	mut h_ta := []u32{len: ta_u32}
	for i in 0 .. h_ta.len {
		seed = seed * 1664525 + 1013904223
		h_ta[i] = seed
	}
	mut h_tb := []u32{len: tb_u32}
	for i in 0 .. h_tb.len {
		seed = seed * 1664525 + 1013904223
		h_tb[i] = seed
	}

	pos_one := w233a_f32_to_f16(1.0)
	neg_one := w233a_f32_to_f16(-1.0)
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		seed = seed * 1664525 + 1013904223
		h_suh_a[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
		seed = seed * 1664525 + 1013904223
		h_suh_b[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		seed = seed * 1664525 + 1013904223
		h_svh_a[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		seed = seed * 1664525 + 1013904223
		h_svh_b[i] = if (seed & 1) == 0 { pos_one } else { neg_one }
	}
	mut h_wda := []u16{len: n_da * k}
	for i in 0 .. h_wda.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_wda[i] = w233a_f32_to_f16(val)
	}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wdb.len {
		seed = seed * 1664525 + 1013904223
		val := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25
		h_wdb[i] = w233a_f32_to_f16(val)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ta := malloc_device(u64(h_ta.len) * 4) or { panic(err) }
	d_tb := malloc_device(u64(h_tb.len) * 4) or { panic(err) }
	d_suh_a := malloc_device(u64(k) * 2) or { panic(err) }
	d_suh_b := malloc_device(u64(k) * 2) or { panic(err) }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic(err) }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic(err) }
	d_wda := malloc_device(u64(h_wda.len) * 2) or { panic(err) }
	d_wdb := malloc_device(u64(h_wdb.len) * 2) or { panic(err) }
	d_work := malloc_device(u64(rows * k) * 2) or { panic(err) }
	d_ref_ya := malloc_device(u64(rows * n_a + canary_n) * 2) or { panic(err) }
	d_ref_yb := malloc_device(u64(rows * n_b + canary_n) * 2) or { panic(err) }
	d_ya := malloc_device(u64(rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(rows * n_b + canary_n) * 2) or { panic(err) }
	d_yda := malloc_device(u64(rows * n_da + canary_n) * 2) or { panic(err) }
	d_ydb := malloc_device(u64(rows * n_db + canary_n) * 2) or { panic(err) }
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
		free_device(d_ref_ya)
		free_device(d_ref_yb)
		free_device(d_ya)
		free_device(d_yb)
		free_device(d_yda)
		free_device(d_ydb)
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_a, h_suh_a.data, u64(k) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_b, h_suh_b.data, u64(k) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	// 1. Eager `es_gemv_exl3_had` with Law 33 NaN poison + trailing canaries.
	w233a_poison_buf_async(d_ref_ya, rows * n_a, canary_n, canary_h, stream)
	w233a_poison_buf_async(d_ref_yb, rows * n_b, canary_n, canary_h, stream)
	assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows), i32(k),
		i32(n_a), i32(bpw), i32(cb), stream) == 0
	assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, i32(rows), i32(k),
		i32(n_b), i32(bpw), i32(cb), stream) == 0

	mut ref_ya := []u16{len: rows * n_a + canary_n}
	mut ref_yb := []u16{len: rows * n_b + canary_n}
	assert memcpy_async(ref_ya.data, d_ref_ya, u64(ref_ya.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(ref_yb.data, d_ref_yb, u64(ref_yb.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert stream_synchronize(stream) == 0

	w233a_check_canaries(ref_ya, rows * n_a, canary_n, canary_h, 'ref_ya')
	w233a_check_canaries(ref_yb, rows * n_b, canary_n, canary_h, 'ref_yb')

	// 2. Eager `es_gemv_exl3_had_dual_ab` with Law 33 NaN poison + trailing canaries.
	cpu_yda := w233a_cpu_dense_ref(h_x, h_wda, rows, k, n_da)
	cpu_ydb := w233a_cpu_dense_ref(h_x, h_wdb, rows, k, n_db)

	w233a_poison_buf_async(d_ya, rows * n_a, canary_n, canary_h, stream)
	w233a_poison_buf_async(d_yb, rows * n_b, canary_n, canary_h, stream)
	w233a_poison_buf_async(d_yda, rows * n_da, canary_n, canary_h, stream)
	w233a_poison_buf_async(d_ydb, rows * n_db, canary_n, canary_h, stream)

	rc := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw), d_tb,
		d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da), d_wdb, d_ydb,
		i32(n_db), i32(rows), i32(k), i32(cb), stream)
	assert rc == 0, 'wave233a eager gemv_exl3_had_dual_ab failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc}'

	mut eager_ya := []u16{len: rows * n_a + canary_n}
	mut eager_yb := []u16{len: rows * n_b + canary_n}
	mut eager_yda := []u16{len: rows * n_da + canary_n}
	mut eager_ydb := []u16{len: rows * n_db + canary_n}
	assert memcpy_async(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_yda.data, d_yda, u64(eager_yda.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert memcpy_async(eager_ydb.data, d_ydb, u64(eager_ydb.len) * 2, cuda_memcpy_device_to_host,
		stream) == 0
	assert stream_synchronize(stream) == 0

	w233a_check_canaries(eager_ya, rows * n_a, canary_n, canary_h, 'eager_ya')
	w233a_check_canaries(eager_yb, rows * n_b, canary_n, canary_h, 'eager_yb')
	w233a_check_canaries(eager_yda, rows * n_da, canary_n, canary_h, 'eager_yda')
	w233a_check_canaries(eager_ydb, rows * n_db, canary_n, canary_h, 'eager_ydb')

	err_ya := w233a_rel_l2_f16(eager_ya, ref_ya, rows * n_a, 'eager_ya')
	err_yb := w233a_rel_l2_f16(eager_yb, ref_yb, rows * n_b, 'eager_yb')
	err_yda := w233a_rel_l2_f32(eager_yda, cpu_yda, rows * n_da, 'eager_yda')
	err_ydb := w233a_rel_l2_f32(eager_ydb, cpu_ydb, rows * n_db, 'eager_ydb')
	assert err_ya < 1e-3, 'wave233a ya rel_l2=${err_ya} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
	assert err_yb < 1e-3, 'wave233a yb rel_l2=${err_yb} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
	assert err_yda < 1e-3, 'wave233a yda rel_l2=${err_yda} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
	assert err_ydb < 1e-3, 'wave233a ydb rel_l2=${err_ydb} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'

	// 3. 10 same-stream CUDA-graph replays covering both `es_gemv_exl3_had` and `es_gemv_exl3_had_dual_ab`.
	assert stream_begin_capture(stream) == 0
	assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows), i32(k),
		i32(n_a), i32(bpw), i32(cb), stream) == 0
	rc_cap := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw), d_tb,
		d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da), d_wdb, d_ydb,
		i32(n_db), i32(rows), i32(k), i32(cb), stream)
	assert rc_cap == 0, 'wave233a graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
	mut gr := voidptr(unsafe { nil })
	mut ex := voidptr(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	mut rep_ref_ya := []u16{len: rows * n_a + canary_n}
	mut rep_ya := []u16{len: rows * n_a + canary_n}
	mut rep_yb := []u16{len: rows * n_b + canary_n}
	mut rep_yda := []u16{len: rows * n_da + canary_n}
	mut rep_ydb := []u16{len: rows * n_db + canary_n}
	for rep in 0 .. 10 {
		w233a_poison_buf_async(d_ref_ya, rows * n_a, canary_n, canary_h, stream)
		w233a_poison_buf_async(d_ya, rows * n_a, canary_n, canary_h, stream)
		w233a_poison_buf_async(d_yb, rows * n_b, canary_n, canary_h, stream)
		w233a_poison_buf_async(d_yda, rows * n_da, canary_n, canary_h, stream)
		w233a_poison_buf_async(d_ydb, rows * n_db, canary_n, canary_h, stream)

		assert graph_launch(ex, stream) == 0, 'wave233a graph_launch failed rows=${rows} bpw=${bpw} cb=${cb} rep=${rep}'
		assert memcpy_async(rep_ref_ya.data, d_ref_ya, u64(rep_ref_ya.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_yda.data, d_yda, u64(rep_yda.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert memcpy_async(rep_ydb.data, d_ydb, u64(rep_ydb.len) * 2, cuda_memcpy_device_to_host,
			stream) == 0
		assert stream_synchronize(stream) == 0

		w233a_check_canaries(rep_ref_ya, rows * n_a, canary_n, canary_h, 'rep_ref_ya')
		w233a_check_canaries(rep_ya, rows * n_a, canary_n, canary_h, 'rep_ya')
		w233a_check_canaries(rep_yb, rows * n_b, canary_n, canary_h, 'rep_yb')
		w233a_check_canaries(rep_yda, rows * n_da, canary_n, canary_h, 'rep_yda')
		w233a_check_canaries(rep_ydb, rows * n_db, canary_n, canary_h, 'rep_ydb')

		for i in 0 .. rows * n_a {
			assert rep_ref_ya[i] == ref_ya[i], 'wave233a ref_ya replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
			assert rep_ya[i] == eager_ya[i], 'wave233a ya replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
		for i in 0 .. rows * n_b {
			assert rep_yb[i] == eager_yb[i], 'wave233a yb replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
		for i in 0 .. rows * n_da {
			assert rep_yda[i] == eager_yda[i], 'wave233a yda replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
		for i in 0 .. rows * n_db {
			assert rep_ydb[i] == eager_ydb[i], 'wave233a ydb replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
		}
	}
}

fn test_gpu_wave233a_uint4_exl3_gemv_had_and_dual_ab() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut seed := u32(0x233A0001)
	for rows in [1, 4, 8] {
		for bpw in [3, 4] {
			for cb in [0, 1, 2] {
				w233a_run_case(rows, bpw, cb, seed)
				seed += 0x10001
			}
		}
	}
}
