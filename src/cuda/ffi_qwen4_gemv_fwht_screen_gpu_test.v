// Qwen4 dual AB parallel FWHT/PDL prefetch, fast wide rows1 dual QKV,
// 4-bit LM-head screen pass1, and dual AB dense split-K pack GPU tests.
module cuda

import math

// =============================================================================
// Source section: ffi_wave210a_gpu_test.v
// =============================================================================

fn wave210a_f32_to_f16(v f32) u16 {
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

fn wave210a_f16_to_f32(h u16) f32 {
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

fn wave210a_rel_l2(got []u16, want []u16, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(wave210a_f16_to_f32(got[i]))
		w := f64(wave210a_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave210a non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave210a_poison_with_canaries(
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
	assert memcpy_sync(d_ya, pa.data, u64(pa.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_yb, pb.data, u64(pb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_yda, pda.data, u64(pda.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ydb, pdb.data, u64(pdb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn wave210a_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave210a ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn test_gpu_wave210a_gemv_exl3_had_dual_ab_parallel_fwht_and_pdl_prefetch() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k := 1024
	n_a := 512
	n_b := 256
	n_da := 32
	n_db := 32
	max_rows := 8
	max_bpw := 4
	canary_n := 64
	canary_h := u16(0xCAFE)

	max_ta_u32 := (k / 16) * (n_a / 16) * 8 * max_bpw
	max_tb_u32 := (k / 16) * (n_b / 16) * 8 * max_bpw

	mut h_x := []u16{len: max_rows * k}
	for i in 0 .. h_x.len {
		h_x[i] = wave210a_f32_to_f16(f32(((i * 29 + 7) % 101) - 50) * 0.02)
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
		h_suh_a[i] = if (i & 1) == 0 { wave210a_f32_to_f16(1.0) } else { wave210a_f32_to_f16(-1.0) }
		h_suh_b[i] = if (i & 2) == 0 { wave210a_f32_to_f16(1.0) } else { wave210a_f32_to_f16(-1.0) }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		h_svh_a[i] = if (i & 1) == 0 { wave210a_f32_to_f16(0.5) } else { wave210a_f32_to_f16(-0.5) }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		h_svh_b[i] = if (i & 2) == 0 { wave210a_f32_to_f16(0.5) } else { wave210a_f32_to_f16(-0.5) }
	}
	mut h_wda := []u16{len: n_da * k}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wda.len {
		h_wda[i] = wave210a_f32_to_f16(f32(((i * 17 + 3) % 41) - 20) * 0.01)
		h_wdb[i] = wave210a_f32_to_f16(f32(((i * 19 + 5) % 41) - 20) * 0.01)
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

	for bpw in [3, 4] {
		for cb in [0, 1] {
			for rows in [1, 4, 8] {
				ea := rows * n_a
				eb := rows * n_b
				eda := rows * n_da
				edb := rows * n_db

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

				wave210a_poison_with_canaries(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb, canary_n,
					canary_h, stream)
				rc := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da),
					d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
				assert rc == 0, 'wave210a eager gemv_exl3_had_dual_ab failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_ya := []u16{len: ea + canary_n}
				mut eager_yb := []u16{len: eb + canary_n}
				mut eager_yda := []u16{len: eda + canary_n}
				mut eager_ydb := []u16{len: edb + canary_n}
				assert memcpy_sync(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yda.data, d_yda, u64(eager_yda.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_ydb.data, d_ydb, u64(eager_ydb.len) * 2, cuda_memcpy_device_to_host) == 0

				wave210a_check_canaries(eager_ya, ea, canary_n, canary_h, 'eager_ya')
				wave210a_check_canaries(eager_yb, eb, canary_n, canary_h, 'eager_yb')
				wave210a_check_canaries(eager_yda, eda, canary_n, canary_h, 'eager_yda')
				wave210a_check_canaries(eager_ydb, edb, canary_n, canary_h, 'eager_ydb')

				err_ya := wave210a_rel_l2(eager_ya, ref_ya, ea)
				err_yb := wave210a_rel_l2(eager_yb, ref_yb, eb)
				err_yda := wave210a_rel_l2(eager_yda, ref_yda, eda)
				err_ydb := wave210a_rel_l2(eager_ydb, ref_ydb, edb)
				assert err_ya < 1e-3, 'wave210a ya rel_l2=${err_ya} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
				assert err_yb < 1e-3, 'wave210a yb rel_l2=${err_yb} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
				assert err_yda < 1e-3, 'wave210a yda rel_l2=${err_yda} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'
				assert err_ydb < 1e-3, 'wave210a ydb rel_l2=${err_ydb} >= 1e-3 rows=${rows} bpw=${bpw} cb=${cb}'

				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a),
					i32(bpw), d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda,
					i32(n_da), d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
				assert rc_cap == 0, 'wave210a graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := voidptr(unsafe { nil })
				mut ex := voidptr(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

				mut rep_ya := []u16{len: ea + canary_n}
				mut rep_yb := []u16{len: eb + canary_n}
				mut rep_yda := []u16{len: eda + canary_n}
				mut rep_ydb := []u16{len: edb + canary_n}
				for rep in 0 .. 3 {
					wave210a_poison_with_canaries(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb,
						canary_n, canary_h, stream)
					assert graph_launch(ex, stream) == 0, 'wave210a graph_launch failed rows=${rows} bpw=${bpw} cb=${cb} rep=${rep}'
					assert stream_synchronize(stream) == 0, 'wave210a graph sync failed rows=${rows} bpw=${bpw} cb=${cb} rep=${rep}'
					assert memcpy_sync(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yda.data, d_yda, u64(rep_yda.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_ydb.data, d_ydb, u64(rep_ydb.len) * 2, cuda_memcpy_device_to_host) == 0

					wave210a_check_canaries(rep_ya, ea, canary_n, canary_h, 'rep_ya')
					wave210a_check_canaries(rep_yb, eb, canary_n, canary_h, 'rep_yb')
					wave210a_check_canaries(rep_yda, eda, canary_n, canary_h, 'rep_yda')
					wave210a_check_canaries(rep_ydb, edb, canary_n, canary_h, 'rep_ydb')

					for i in 0 .. ea {
						assert rep_ya[i] == eager_ya[i], 'wave210a ya replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. eb {
						assert rep_yb[i] == eager_yb[i], 'wave210a yb replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. eda {
						assert rep_yda[i] == eager_yda[i], 'wave210a yda replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
					for i in 0 .. edb {
						assert rep_ydb[i] == eager_ydb[i], 'wave210a ydb replay bit drift rows=${rows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave216a_gpu_test.v
// =============================================================================

fn wave216a_f32_to_f16(v f32) u16 {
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

fn wave216a_f16_to_f32(h u16) f32 {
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

fn wave216a_rel_l2(got []u16, want []u16, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(wave216a_f16_to_f32(got[i]))
		w := f64(wave216a_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave216a ${label} non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave216a_poison_buf(d_ptr voidptr, n int, canary_n int, canary_h u16) {
	f16_qnan := u16(0x7e00)
	mut p := []u16{len: n + canary_n, init: f16_qnan}
	for i in 0 .. canary_n {
		p[n + i] = canary_h
	}
	assert memcpy_sync(d_ptr, p.data, u64(p.len) * 2, cuda_memcpy_host_to_device) == 0
}

fn wave216a_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave216a ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn test_gpu_wave216a_fast_wide_rows1_dual_had_qkv_parity_and_graph() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k := 1024
	n_a := 512
	n_b := 256
	n_da := 32
	n_db := 32
	q_n := 512
	k_n := 256
	v_n := 256
	head_dim := 128
	max_bpw := 6
	canary_n := 64
	canary_h := u16(0xCAFE)

	max_ta_u32 := (k / 16) * (n_a / 16) * 8 * max_bpw
	max_tb_u32 := (k / 16) * (n_b / 16) * 8 * max_bpw

	mut h_x := []u16{len: 2 * k}
	for i in 0 .. h_x.len {
		h_x[i] = wave216a_f32_to_f16(f32(((i * 29 + 7) % 101) - 50) * 0.02)
	}
	mut h_ta := []u32{len: max_ta_u32}
	for i in 0 .. h_ta.len {
		h_ta[i] = u32((u64(i) * 2654435761 + 0x13579BDF) & 0xFFFFFFFF)
	}
	mut h_tb := []u32{len: max_tb_u32}
	for i in 0 .. h_tb.len {
		h_tb[i] = u32((u64(i) * 2246822519 + 0x2468ACE0) & 0xFFFFFFFF)
	}
	mut h_tc := []u32{len: max_tb_u32}
	for i in 0 .. h_tc.len {
		h_tc[i] = u32((u64(i) * 3266489917 + 0x369CF258) & 0xFFFFFFFF)
	}
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		h_suh_a[i] = if (i & 1) == 0 { wave216a_f32_to_f16(1.0) } else { wave216a_f32_to_f16(-1.0) }
		h_suh_b[i] = if (i & 2) == 0 { wave216a_f32_to_f16(1.0) } else { wave216a_f32_to_f16(-1.0) }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		h_svh_a[i] = if (i & 1) == 0 { wave216a_f32_to_f16(0.5) } else { wave216a_f32_to_f16(-0.5) }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		h_svh_b[i] = if (i & 2) == 0 { wave216a_f32_to_f16(0.5) } else { wave216a_f32_to_f16(-0.5) }
	}
	mut h_wda := []u16{len: n_da * k}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wda.len {
		h_wda[i] = wave216a_f32_to_f16(f32(((i * 17 + 3) % 41) - 20) * 0.01)
		h_wdb[i] = wave216a_f32_to_f16(f32(((i * 19 + 5) % 41) - 20) * 0.01)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic('malloc_device d_x failed') }
	d_ta := malloc_device(u64(h_ta.len) * 4) or { panic('malloc_device d_ta failed') }
	d_tb := malloc_device(u64(h_tb.len) * 4) or { panic('malloc_device d_tb failed') }
	d_tc := malloc_device(u64(h_tc.len) * 4) or { panic('malloc_device d_tc failed') }
	d_suh_a := malloc_device(u64(k) * 2) or { panic('malloc_device d_suh_a failed') }
	d_suh_b := malloc_device(u64(k) * 2) or { panic('malloc_device d_suh_b failed') }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic('malloc_device d_svh_a failed') }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic('malloc_device d_svh_b failed') }
	d_wda := malloc_device(u64(h_wda.len) * 2) or { panic('malloc_device d_wda failed') }
	d_wdb := malloc_device(u64(h_wdb.len) * 2) or { panic('malloc_device d_wdb failed') }
	d_work := malloc_device(u64(2 * k) * 2) or { panic('malloc_device d_work failed') }

	d_ya := malloc_device(u64(n_a + canary_n) * 2) or { panic('malloc_device d_ya failed') }
	d_yb := malloc_device(u64(n_b + canary_n) * 2) or { panic('malloc_device d_yb failed') }
	d_yda := malloc_device(u64(n_da + canary_n) * 2) or { panic('malloc_device d_yda failed') }
	d_ydb := malloc_device(u64(n_db + canary_n) * 2) or { panic('malloc_device d_ydb failed') }
	d_ref_ya := malloc_device(u64(2 * n_a) * 2) or { panic('malloc_device d_ref_ya failed') }
	d_ref_yb := malloc_device(u64(n_b) * 2) or { panic('malloc_device d_ref_yb failed') }
	d_ref_yc := malloc_device(u64(v_n) * 2) or { panic('malloc_device d_ref_yc failed') }
	d_ref_yda := malloc_device(u64(n_da) * 2) or { panic('malloc_device d_ref_yda failed') }
	d_ref_ydb := malloc_device(u64(n_db) * 2) or { panic('malloc_device d_ref_ydb failed') }

	d_q_out := malloc_device(u64(q_n / 2 + canary_n) * 2) or { panic('malloc_device d_q_out failed') }
	d_g_out := malloc_device(u64(q_n / 2 + canary_n) * 2) or { panic('malloc_device d_g_out failed') }
	d_k_out := malloc_device(u64(k_n + canary_n) * 2) or { panic('malloc_device d_k_out failed') }
	d_v_out := malloc_device(u64(v_n + canary_n) * 2) or { panic('malloc_device d_v_out failed') }

	defer {
		free_device(d_x)
		free_device(d_ta)
		free_device(d_tb)
		free_device(d_tc)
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
		free_device(d_ref_yc)
		free_device(d_ref_yda)
		free_device(d_ref_ydb)
		free_device(d_q_out)
		free_device(d_g_out)
		free_device(d_k_out)
		free_device(d_v_out)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_tc, h_tc.data, u64(h_tc.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_a, h_suh_a.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_b, h_suh_b.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device) == 0

	cb := 0
	for bpw in [3, 4, 5, 6] {
		// 1. es_gemv_exl3_had (rows == 1, suh == nullptr) -> fast_wide_nt8
		// Reference: rows == 2, row 0
		assert gemv_exl3_had(d_x, d_ta, unsafe { nil }, d_svh_a, d_work, d_ref_ya, 2, i32(k),
			i32(n_a), i32(bpw), i32(cb), stream) == 0
		assert stream_synchronize(stream) == 0
		mut ref_had := []u16{len: n_a}
		assert memcpy_sync(ref_had.data, d_ref_ya, u64(n_a) * 2, cuda_memcpy_device_to_host) == 0

		wave216a_poison_buf(d_ya, n_a, canary_n, canary_h)
		assert stream_synchronize(stream) == 0
		assert gemv_exl3_had(d_x, d_ta, unsafe { nil }, d_svh_a, d_work, d_ya, 1, i32(k), i32(n_a),
			i32(bpw), i32(cb), stream) == 0
		assert stream_synchronize(stream) == 0
		mut eager_had := []u16{len: n_a + canary_n}
		assert memcpy_sync(eager_had.data, d_ya, u64(eager_had.len) * 2, cuda_memcpy_device_to_host) == 0
		wave216a_check_canaries(eager_had, n_a, canary_n, canary_h, 'had_eager')
		err_had := wave216a_rel_l2(eager_had, ref_had, n_a, 'had_bpw${bpw}')
		assert err_had < 1e-3, 'wave216a had rel_l2=${err_had} >= 1e-3 bpw=${bpw}'

		assert stream_begin_capture(stream) == 0
		assert gemv_exl3_had(d_x, d_ta, unsafe { nil }, d_svh_a, d_work, d_ya, 1, i32(k), i32(n_a),
			i32(bpw), i32(cb), stream) == 0
		mut gr_had := voidptr(unsafe { nil })
		mut ex_had := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr_had, &ex_had) == 0
		mut rep_had := []u16{len: n_a + canary_n}
		for rep in 0 .. 3 {
			wave216a_poison_buf(d_ya, n_a, canary_n, canary_h)
			assert stream_synchronize(stream) == 0
			assert graph_launch(ex_had, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(rep_had.data, d_ya, u64(rep_had.len) * 2, cuda_memcpy_device_to_host) == 0
			wave216a_check_canaries(rep_had, n_a, canary_n, canary_h, 'had_rep${rep}')
			for i in 0 .. n_a {
				assert rep_had[i] == eager_had[i], 'wave216a had replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr_had, ex_had)

		// 2. es_gemv_exl3_had_dual_ab (rows == 1) -> fast_wide_dual_same_lo / fast_wide_dual_same
		assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, 1, i32(k), i32(n_a),
			i32(bpw), i32(cb), stream) == 0
		assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, 1, i32(k), i32(n_b),
			i32(bpw), i32(cb), stream) == 0
		assert gemv_dense_dual(d_x, d_wda, d_ref_yda, i32(n_da), d_wdb, d_ref_ydb, i32(n_db), 1,
			i32(k), stream) == 0
		assert stream_synchronize(stream) == 0

		mut ref_ya := []u16{len: n_a}
		mut ref_yb := []u16{len: n_b}
		mut ref_yda := []u16{len: n_da}
		mut ref_ydb := []u16{len: n_db}
		assert memcpy_sync(ref_ya.data, d_ref_ya, u64(n_a) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_yb.data, d_ref_yb, u64(n_b) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_yda.data, d_ref_yda, u64(n_da) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_ydb.data, d_ref_ydb, u64(n_db) * 2, cuda_memcpy_device_to_host) == 0

		wave216a_poison_buf(d_ya, n_a, canary_n, canary_h)
		wave216a_poison_buf(d_yb, n_b, canary_n, canary_h)
		wave216a_poison_buf(d_yda, n_da, canary_n, canary_h)
		wave216a_poison_buf(d_ydb, n_db, canary_n, canary_h)
		assert stream_synchronize(stream) == 0
		assert gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw), d_tb,
			d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da), d_wdb, d_ydb,
			i32(n_db), 1, i32(k), i32(cb), stream) == 0
		assert stream_synchronize(stream) == 0

		mut eager_ya := []u16{len: n_a + canary_n}
		mut eager_yb := []u16{len: n_b + canary_n}
		mut eager_yda := []u16{len: n_da + canary_n}
		mut eager_ydb := []u16{len: n_db + canary_n}
		assert memcpy_sync(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_yda.data, d_yda, u64(eager_yda.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_ydb.data, d_ydb, u64(eager_ydb.len) * 2, cuda_memcpy_device_to_host) == 0

		wave216a_check_canaries(eager_ya, n_a, canary_n, canary_h, 'dual_ya')
		wave216a_check_canaries(eager_yb, n_b, canary_n, canary_h, 'dual_yb')
		wave216a_check_canaries(eager_yda, n_da, canary_n, canary_h, 'dual_yda')
		wave216a_check_canaries(eager_ydb, n_db, canary_n, canary_h, 'dual_ydb')

		assert wave216a_rel_l2(eager_ya, ref_ya, n_a, 'dual_ya_bpw${bpw}') < 1e-3
		assert wave216a_rel_l2(eager_yb, ref_yb, n_b, 'dual_yb_bpw${bpw}') < 1e-3
		assert wave216a_rel_l2(eager_yda, ref_yda, n_da, 'dual_yda_bpw${bpw}') < 1e-3
		assert wave216a_rel_l2(eager_ydb, ref_ydb, n_db, 'dual_ydb_bpw${bpw}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw), d_tb,
			d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da), d_wdb, d_ydb,
			i32(n_db), 1, i32(k), i32(cb), stream) == 0
		mut gr_dual := voidptr(unsafe { nil })
		mut ex_dual := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr_dual, &ex_dual) == 0

		mut rep_ya := []u16{len: n_a + canary_n}
		mut rep_yb := []u16{len: n_b + canary_n}
		mut rep_yda := []u16{len: n_da + canary_n}
		mut rep_ydb := []u16{len: n_db + canary_n}
		for rep in 0 .. 3 {
			wave216a_poison_buf(d_ya, n_a, canary_n, canary_h)
			wave216a_poison_buf(d_yb, n_b, canary_n, canary_h)
			wave216a_poison_buf(d_yda, n_da, canary_n, canary_h)
			wave216a_poison_buf(d_ydb, n_db, canary_n, canary_h)
			assert stream_synchronize(stream) == 0
			assert graph_launch(ex_dual, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_yda.data, d_yda, u64(rep_yda.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_ydb.data, d_ydb, u64(rep_ydb.len) * 2, cuda_memcpy_device_to_host) == 0
			wave216a_check_canaries(rep_ya, n_a, canary_n, canary_h, 'dual_rep_ya')
			wave216a_check_canaries(rep_yb, n_b, canary_n, canary_h, 'dual_rep_yb')
			wave216a_check_canaries(rep_yda, n_da, canary_n, canary_h, 'dual_rep_yda')
			wave216a_check_canaries(rep_ydb, n_db, canary_n, canary_h, 'dual_rep_ydb')
			for i in 0 .. n_a {
				assert rep_ya[i] == eager_ya[i], 'wave216a dual ya replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
			for i in 0 .. n_b {
				assert rep_yb[i] == eager_yb[i], 'wave216a dual yb replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
			for i in 0 .. n_da {
				assert rep_yda[i] == eager_yda[i], 'wave216a dual yda replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
			for i in 0 .. n_db {
				assert rep_ydb[i] == eager_ydb[i], 'wave216a dual ydb replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr_dual, ex_dual)

		// 3. es_gemv_exl3_had_qkv_deinterleave (rows == 1) -> fast_wide_qkv
		assert gemv_exl3_had(d_x, d_tc, d_suh_b, d_svh_b, d_work, d_ref_yc, 1, i32(k), i32(v_n),
			i32(bpw), i32(cb), stream) == 0
		assert stream_synchronize(stream) == 0
		mut ref_v := []u16{len: v_n}
		assert memcpy_sync(ref_v.data, d_ref_yc, u64(v_n) * 2, cuda_memcpy_device_to_host) == 0
		// Deinterleave ref_ya (q_n = 512, head_dim = 128 -> 2 heads of [Q(128), Gate(128)])
		half_q := q_n / 2
		mut ref_q := []u16{len: half_q}
		mut ref_g := []u16{len: half_q}
		num_heads := half_q / head_dim
		for h in 0 .. num_heads {
			for d in 0 .. head_dim {
				ref_q[h * head_dim + d] = ref_ya[(2 * h) * head_dim + d]
				ref_g[h * head_dim + d] = ref_ya[(2 * h + 1) * head_dim + d]
			}
		}

		wave216a_poison_buf(d_q_out, half_q, canary_n, canary_h)
		wave216a_poison_buf(d_g_out, half_q, canary_n, canary_h)
		wave216a_poison_buf(d_k_out, k_n, canary_n, canary_h)
		wave216a_poison_buf(d_v_out, v_n, canary_n, canary_h)
		assert stream_synchronize(stream) == 0
		assert gemv_exl3_had_qkv_deinterleave(d_x, d_ta, d_suh_a, d_svh_a, d_q_out, d_g_out,
			i32(q_n), i32(bpw), i32(head_dim), d_tb, d_suh_b, d_svh_b, d_k_out, i32(k_n),
			i32(bpw), d_tc, d_suh_b, d_svh_b, d_v_out, i32(v_n), i32(bpw), 1, i32(k), i32(cb),
			stream) == 0
		assert stream_synchronize(stream) == 0

		mut eager_q := []u16{len: half_q + canary_n}
		mut eager_g := []u16{len: half_q + canary_n}
		mut eager_k := []u16{len: k_n + canary_n}
		mut eager_v := []u16{len: v_n + canary_n}
		assert memcpy_sync(eager_q.data, d_q_out, u64(eager_q.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_g.data, d_g_out, u64(eager_g.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_k.data, d_k_out, u64(eager_k.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_v.data, d_v_out, u64(eager_v.len) * 2, cuda_memcpy_device_to_host) == 0

		wave216a_check_canaries(eager_q, half_q, canary_n, canary_h, 'qkv_q')
		wave216a_check_canaries(eager_g, half_q, canary_n, canary_h, 'qkv_g')
		wave216a_check_canaries(eager_k, k_n, canary_n, canary_h, 'qkv_k')
		wave216a_check_canaries(eager_v, v_n, canary_n, canary_h, 'qkv_v')

		assert wave216a_rel_l2(eager_q, ref_q, half_q, 'qkv_q_bpw${bpw}') < 1e-3
		assert wave216a_rel_l2(eager_g, ref_g, half_q, 'qkv_g_bpw${bpw}') < 1e-3
		assert wave216a_rel_l2(eager_k, ref_yb, k_n, 'qkv_k_bpw${bpw}') < 1e-3
		assert wave216a_rel_l2(eager_v, ref_v, v_n, 'qkv_v_bpw${bpw}') < 1e-3

		assert stream_begin_capture(stream) == 0
		assert gemv_exl3_had_qkv_deinterleave(d_x, d_ta, d_suh_a, d_svh_a, d_q_out, d_g_out,
			i32(q_n), i32(bpw), i32(head_dim), d_tb, d_suh_b, d_svh_b, d_k_out, i32(k_n),
			i32(bpw), d_tc, d_suh_b, d_svh_b, d_v_out, i32(v_n), i32(bpw), 1, i32(k), i32(cb),
			stream) == 0
		mut gr_qkv := voidptr(unsafe { nil })
		mut ex_qkv := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr_qkv, &ex_qkv) == 0

		mut rep_q := []u16{len: half_q + canary_n}
		mut rep_g := []u16{len: half_q + canary_n}
		mut rep_k := []u16{len: k_n + canary_n}
		mut rep_v := []u16{len: v_n + canary_n}
		for rep in 0 .. 3 {
			wave216a_poison_buf(d_q_out, half_q, canary_n, canary_h)
			wave216a_poison_buf(d_g_out, half_q, canary_n, canary_h)
			wave216a_poison_buf(d_k_out, k_n, canary_n, canary_h)
			wave216a_poison_buf(d_v_out, v_n, canary_n, canary_h)
			assert stream_synchronize(stream) == 0
			assert graph_launch(ex_qkv, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(rep_q.data, d_q_out, u64(rep_q.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_g.data, d_g_out, u64(rep_g.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_k.data, d_k_out, u64(rep_k.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_v.data, d_v_out, u64(rep_v.len) * 2, cuda_memcpy_device_to_host) == 0
			wave216a_check_canaries(rep_q, half_q, canary_n, canary_h, 'qkv_rep_q')
			wave216a_check_canaries(rep_g, half_q, canary_n, canary_h, 'qkv_rep_g')
			wave216a_check_canaries(rep_k, k_n, canary_n, canary_h, 'qkv_rep_k')
			wave216a_check_canaries(rep_v, v_n, canary_n, canary_h, 'qkv_rep_v')
			for i in 0 .. half_q {
				assert rep_q[i] == eager_q[i], 'wave216a qkv q replay bit drift bpw=${bpw} rep=${rep} i=${i}'
				assert rep_g[i] == eager_g[i], 'wave216a qkv g replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
			for i in 0 .. k_n {
				assert rep_k[i] == eager_k[i], 'wave216a qkv k replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
			for i in 0 .. v_n {
				assert rep_v[i] == eager_v[i], 'wave216a qkv v replay bit drift bpw=${bpw} rep=${rep} i=${i}'
			}
		}
		graph_destroy_pair(gr_qkv, ex_qkv)
	}
}

// =============================================================================
// Source section: ffi_wave218c_gpu_test.v
// =============================================================================

fn w218c_f32_to_f16(v f32) u16 {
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

fn w218c_f16_to_f32(h u16) f32 {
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

fn test_wave218c_lm_head_screen_pass1_4bit_rows_1_4_8() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	k_dim := 2560
	n_dim := 1024
	bpw := 4
	cb := 0
	max_rows := 8
	canary_n := 32
	// Law 33 NaN poison (0x7E00 packed into i32) and trailing canary (0xCAFE packed into i32).
	nan_i32 := i32(0x7E007E00)
	canary_i32 := i32(0xCAFECAFE)

	mut h_suh := []u16{len: k_dim}
	for i in 0 .. k_dim {
		h_suh[i] = w218c_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	mut h_svh := []u16{len: n_dim}
	for i in 0 .. n_dim {
		h_svh[i] = w218c_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	trellis_u32 := (k_dim / 16) * (n_dim / 16) * (8 * bpw)
	mut h_trellis := []u32{len: trellis_u32}
	mut seed := u32(0x218C0001)
	for i in 0 .. trellis_u32 {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}

	mut h_x := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.63 + 0.11) * 0.08)
			h_x[r * k_dim + d] = w218c_f32_to_f16(v)
		}
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_trellis := malloc_device(u64(trellis_u32) * 4) or { panic(err) }
	d_suh := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_svh := malloc_device(u64(n_dim) * 2) or { panic(err) }
	d_hi_nibbles := malloc_device(u64(n_dim) * u64(k_dim / 2)) or { panic(err) }
	d_scales_f16 := malloc_device(u64(n_dim) * u64(k_dim / 128) * 2) or { panic(err) }
	d_w_f32 := malloc_device(u64(n_dim) * u64(k_dim) * 4) or { panic(err) }
	d_out_tokens := malloc_device(u64(max_rows + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_trellis)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_hi_nibbles)
		free_device(d_scales_f16)
		free_device(d_w_f32)
		free_device(d_out_tokens)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis, h_trellis.data, u64(trellis_u32) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(n_dim) * 2, cuda_memcpy_host_to_device) == 0

	// Build 4-bit screen table from EXL3 weights.
	assert unsafe {
		build_lm_head_screen_4bit_exl3(d_trellis, d_suh, d_svh, &u8(d_hi_nibbles), d_scales_f16,
			i32(k_dim), i32(n_dim), i32(bpw), i32(cb), stream)
	} == 0
	assert stream_synchronize(stream) == 0

	// Dequantize EXL3 weights to host FP32 for exact CPU FP32 reference argmax.
	assert eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_w_f32, k_dim, n_dim, bpw, cb, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_w_f32 := []f32{len: n_dim * k_dim}
	assert memcpy_sync(h_w_f32.data, d_w_f32, u64(h_w_f32.len) * 4, cuda_memcpy_device_to_host) == 0

	// Compute exact CPU FP32 reference argmax for each row in 0..max_rows.
	mut ref_argmax := []i32{len: max_rows}
	for r in 0 .. max_rows {
		mut x_f32 := []f32{len: k_dim}
		for d in 0 .. k_dim {
			x_f32[d] = w218c_f16_to_f32(h_x[r * k_dim + d])
		}
		mut best_v := i32(0)
		mut best_logit := f32(-1e30)
		for v in 0 .. n_dim {
			row_off := v * k_dim
			mut acc := f32(0.0)
			for d in 0 .. k_dim {
				acc += x_f32[d] * h_w_f32[row_off + d]
			}
			if acc > best_logit {
				best_logit = acc
				best_v = i32(v)
			}
		}
		ref_argmax[r] = best_v
	}

	for rows in [1, 4, 8] {
		mut h_poison := []i32{len: rows + canary_n}
		for i in 0 .. rows {
			h_poison[i] = nan_i32
		}
		for c in 0 .. canary_n {
			h_poison[rows + c] = canary_i32
		}

		// Eager launch with Law 33 NaN poison + trailing canary.
		assert memcpy_sync(d_out_tokens, h_poison.data, u64(h_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		rc := unsafe {
			if rows == 1 {
				lm_head_screen_argmax_f16(d_x, &u8(d_hi_nibbles), d_scales_f16, d_trellis, d_suh,
					d_svh, i32(k_dim), i32(n_dim), i32(bpw), i32(cb), &i32(d_out_tokens), stream)
			} else {
				lm_head_screen_argmax_f16_rows(d_x, &u8(d_hi_nibbles), d_scales_f16, d_trellis,
					d_suh, d_svh, i32(rows), i32(k_dim), i32(n_dim), i32(bpw), i32(cb),
					&i32(d_out_tokens), stream)
			}
		}
		assert rc == 0, 'wave218c eager failed rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut eager_out := []i32{len: rows + canary_n}
		assert memcpy_sync(eager_out.data, d_out_tokens, u64(eager_out.len) * 4, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert eager_out[rows + c] == canary_i32, 'wave218c eager canary corrupted rows=${rows} c=${c}'
		}
		for r in 0 .. rows {
			assert eager_out[r] >= 0 && eager_out[r] < i32(n_dim), 'wave218c out of range rows=${rows} r=${r}: got=${eager_out[r]}'
			assert eager_out[r] == ref_argmax[r], 'wave218c argmax mismatch rows=${rows} r=${r}: got=${eager_out[r]} ref=${ref_argmax[r]}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
		assert stream_begin_capture(stream) == 0
		rc_cap := unsafe {
			if rows == 1 {
				lm_head_screen_argmax_f16(d_x, &u8(d_hi_nibbles), d_scales_f16, d_trellis, d_suh,
					d_svh, i32(k_dim), i32(n_dim), i32(bpw), i32(cb), &i32(d_out_tokens), stream)
			} else {
				lm_head_screen_argmax_f16_rows(d_x, &u8(d_hi_nibbles), d_scales_f16, d_trellis,
					d_suh, d_svh, i32(rows), i32(k_dim), i32(n_dim), i32(bpw), i32(cb),
					&i32(d_out_tokens), stream)
			}
		}
		assert rc_cap == 0, 'wave218c graph capture failed rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		for rep in 0 .. 3 {
			assert memcpy_sync(d_out_tokens, h_poison.data, u64(h_poison.len) * 4, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut g_out := []i32{len: rows + canary_n}
			assert memcpy_sync(g_out.data, d_out_tokens, u64(g_out.len) * 4, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert g_out[rows + c] == canary_i32, 'wave218c graph canary corrupted rows=${rows} rep=${rep} c=${c}'
			}
			for r in 0 .. rows {
				assert g_out[r] == eager_out[r], 'wave218c graph mismatch rows=${rows} rep=${rep} r=${r}: got=${g_out[r]} eager=${eager_out[r]}'
			}
		}
		graph_destroy_pair(gr, ex)
	}
}

// =============================================================================
// Source section: ffi_wave219b_gpu_test.v
// =============================================================================

fn wave219b_f32_to_f16(v f32) u16 {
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

fn wave219b_f16_to_f32(h u16) f32 {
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

fn wave219b_rel_l2_f16(got []u16, want []u16, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(wave219b_f16_to_f32(got[i]))
		w := f64(wave219b_f16_to_f32(want[i]))
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave219b non-finite output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave219b_rel_l2_f32(got []u16, want []f32, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(wave219b_f16_to_f32(got[i]))
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave219b non-finite dense output at idx=${i}: bits=0x${got[i]:04x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave219b_cpu_dense_ref(h_x []u16, h_w []u16, rows int, k int, n_out int) []f32 {
	mut out := []f32{len: rows * n_out}
	for r in 0 .. rows {
		for col in 0 .. n_out {
			mut acc := f32(0.0)
			for j in 0 .. k {
				xv := wave219b_f16_to_f32(h_x[r * k + j])
				wv := wave219b_f16_to_f32(h_w[col * k + j])
				acc += xv * wv
			}
			out[r * n_out + col] = acc
		}
	}
	return out
}

fn wave219b_poison_with_canaries(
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
	assert memcpy_sync(d_ya, pa.data, u64(pa.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_yb, pb.data, u64(pb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_yda, pda.data, u64(pda.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ydb, pdb.data, u64(pdb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn wave219b_check_canaries(buf []u16, n int, canary_n int, canary_h u16, label string) {
	for i in 0 .. canary_n {
		assert buf[n + i] == canary_h, 'wave219b ${label} trailing canary clobbered at +${i}: got=0x${buf[n + i]:04x} want=0x${canary_h:04x}'
	}
}

fn test_gpu_wave219b_dual_ab_dense_splitk_pack() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	k := 1024
	n_a := 512
	n_b := 256
	max_n_da := 32
	max_n_db := 32
	max_rows := 8
	max_bpw := 4
	canary_n := 64
	canary_h := u16(0xCAFE)

	max_ta_u32 := (k / 16) * (n_a / 16) * 8 * max_bpw
	max_tb_u32 := (k / 16) * (n_b / 16) * 8 * max_bpw

	mut h_x := []u16{len: max_rows * k}
	for i in 0 .. h_x.len {
		h_x[i] = wave219b_f32_to_f16(f32(((i * 31 + 11) % 97) - 48) * 0.02)
	}
	mut h_ta := []u32{len: max_ta_u32}
	for i in 0 .. h_ta.len {
		h_ta[i] = u32((u64(i) * 2654435761 + 0x219B0001) & 0xFFFFFFFF)
	}
	mut h_tb := []u32{len: max_tb_u32}
	for i in 0 .. h_tb.len {
		h_tb[i] = u32((u64(i) * 2246822519 + 0x219B0002) & 0xFFFFFFFF)
	}
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		h_suh_a[i] = if (i & 1) == 0 { wave219b_f32_to_f16(1.0) } else { wave219b_f32_to_f16(-1.0) }
		h_suh_b[i] = if (i & 2) == 0 { wave219b_f32_to_f16(1.0) } else { wave219b_f32_to_f16(-1.0) }
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		h_svh_a[i] = if (i & 1) == 0 { wave219b_f32_to_f16(0.5) } else { wave219b_f32_to_f16(-0.5) }
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		h_svh_b[i] = if (i & 2) == 0 { wave219b_f32_to_f16(0.5) } else { wave219b_f32_to_f16(-0.5) }
	}
	mut h_wda := []u16{len: max_n_da * k}
	mut h_wdb := []u16{len: max_n_db * k}
	for i in 0 .. h_wda.len {
		h_wda[i] = wave219b_f32_to_f16(f32(((i * 17 + 3) % 41) - 20) * 0.01)
		h_wdb[i] = wave219b_f32_to_f16(f32(((i * 19 + 5) % 41) - 20) * 0.01)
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
	d_yda := malloc_device(u64(max_rows * max_n_da + canary_n) * 2) or { panic('malloc_device d_yda failed') }
	d_ydb := malloc_device(u64(max_rows * max_n_db + canary_n) * 2) or { panic('malloc_device d_ydb failed') }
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

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_a, h_suh_a.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_b, h_suh_b.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device) == 0

	dense_shapes := [[32, 32], [20, 18]]
	for shape in dense_shapes {
		n_da := shape[0]
		n_db := shape[1]
		for bpw in [3, 4] {
			cb := 0
			for rows in [1, 4, 8] {
				ea := rows * n_a
				eb := rows * n_b
				eda := rows * n_da
				edb := rows * n_db

				assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows),
					i32(k), i32(n_a), i32(bpw), i32(cb), stream) == 0
				assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, i32(rows),
					i32(k), i32(n_b), i32(bpw), i32(cb), stream) == 0
				assert stream_synchronize(stream) == 0

				mut ref_ya := []u16{len: ea}
				mut ref_yb := []u16{len: eb}
				assert memcpy_sync(ref_ya.data, d_ref_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_yb.data, d_ref_yb, u64(eb) * 2, cuda_memcpy_device_to_host) == 0
				cpu_yda := wave219b_cpu_dense_ref(h_x, h_wda, rows, k, n_da)
				cpu_ydb := wave219b_cpu_dense_ref(h_x, h_wdb, rows, k, n_db)

				wave219b_poison_with_canaries(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb, canary_n,
					canary_h, stream)
				rc := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda, i32(n_da),
					d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
				assert rc == 0, 'wave219b eager gemv_exl3_had_dual_ab failed rows=${rows} bpw=${bpw} n_da=${n_da} n_db=${n_db}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_ya := []u16{len: ea + canary_n}
				mut eager_yb := []u16{len: eb + canary_n}
				mut eager_yda := []u16{len: eda + canary_n}
				mut eager_ydb := []u16{len: edb + canary_n}
				assert memcpy_sync(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yda.data, d_yda, u64(eager_yda.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_ydb.data, d_ydb, u64(eager_ydb.len) * 2, cuda_memcpy_device_to_host) == 0

				wave219b_check_canaries(eager_ya, ea, canary_n, canary_h, 'eager_ya')
				wave219b_check_canaries(eager_yb, eb, canary_n, canary_h, 'eager_yb')
				wave219b_check_canaries(eager_yda, eda, canary_n, canary_h, 'eager_yda')
				wave219b_check_canaries(eager_ydb, edb, canary_n, canary_h, 'eager_ydb')

				err_ya := wave219b_rel_l2_f16(eager_ya, ref_ya, ea)
				err_yb := wave219b_rel_l2_f16(eager_yb, ref_yb, eb)
				err_yda := wave219b_rel_l2_f32(eager_yda, cpu_yda, eda)
				err_ydb := wave219b_rel_l2_f32(eager_ydb, cpu_ydb, edb)
				assert err_ya < 1e-3, 'wave219b ya rel_l2=${err_ya} >= 1e-3 rows=${rows} bpw=${bpw}'
				assert err_yb < 1e-3, 'wave219b yb rel_l2=${err_yb} >= 1e-3 rows=${rows} bpw=${bpw}'
				assert err_yda < 1e-3, 'wave219b yda rel_l2=${err_yda} >= 1e-3 rows=${rows} n_da=${n_da}'
				assert err_ydb < 1e-3, 'wave219b ydb rel_l2=${err_ydb} >= 1e-3 rows=${rows} n_db=${n_db}'

				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had_dual_ab(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a),
					i32(bpw), d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), d_wda, d_yda,
					i32(n_da), d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), i32(cb), stream)
				assert rc_cap == 0, 'wave219b graph capture failed rows=${rows} bpw=${bpw}: rc=${rc_cap}'
				mut gr := voidptr(unsafe { nil })
				mut ex := voidptr(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

				mut rep_ya := []u16{len: ea + canary_n}
				mut rep_yb := []u16{len: eb + canary_n}
				mut rep_yda := []u16{len: eda + canary_n}
				mut rep_ydb := []u16{len: edb + canary_n}
				for rep in 0 .. 3 {
					wave219b_poison_with_canaries(d_ya, ea, d_yb, eb, d_yda, eda, d_ydb, edb,
						canary_n, canary_h, stream)
					assert graph_launch(ex, stream) == 0, 'wave219b graph_launch failed rows=${rows} rep=${rep}'
					assert stream_synchronize(stream) == 0, 'wave219b graph sync failed rows=${rows} rep=${rep}'
					assert memcpy_sync(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yda.data, d_yda, u64(rep_yda.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_ydb.data, d_ydb, u64(rep_ydb.len) * 2, cuda_memcpy_device_to_host) == 0

					wave219b_check_canaries(rep_ya, ea, canary_n, canary_h, 'rep_ya')
					wave219b_check_canaries(rep_yb, eb, canary_n, canary_h, 'rep_yb')
					wave219b_check_canaries(rep_yda, eda, canary_n, canary_h, 'rep_yda')
					wave219b_check_canaries(rep_ydb, edb, canary_n, canary_h, 'rep_ydb')

					for i in 0 .. ea {
						assert rep_ya[i] == eager_ya[i], 'wave219b ya replay bit drift rows=${rows} rep=${rep} i=${i}'
					}
					for i in 0 .. eb {
						assert rep_yb[i] == eager_yb[i], 'wave219b yb replay bit drift rows=${rows} rep=${rep} i=${i}'
					}
					for i in 0 .. eda {
						assert rep_yda[i] == eager_yda[i], 'wave219b yda replay bit drift rows=${rows} rep=${rep} i=${i}'
					}
					for i in 0 .. edb {
						assert rep_ydb[i] == eager_ydb[i], 'wave219b ydb replay bit drift rows=${rows} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}
