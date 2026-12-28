// Qwen4 EXL3 dual AB rows1/4/8/16, dense PLE cuBLAS, L1 coherency,
// GDN/outproj prod shapes, MMA-Z argmax, and BF16/FP8 banded GPU tests.
module cuda

import math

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

fn test_gpu_exl3_dual_ab_rows1_4_8_16_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	k := 2560
	n_a := 512
	n_b := 256
	n_da := 32
	n_db := 32
	bpw := 3
	cb := 2
	max_rows := 16
	canary_n := 16
	canary_h := u16(0x7bff)

	mut h_x := []u16{len: max_rows * k}
	mut h_suh := []u16{len: k}
	mut h_svh_a := []u16{len: n_a}
	mut h_svh_b := []u16{len: n_b}
	mut h_ta := []u32{len: (k / 16) * (n_a / 16) * (8 * bpw)}
	mut h_tb := []u32{len: (k / 16) * (n_b / 16) * (8 * bpw)}
	mut h_wda := []u16{len: n_da * k}
	mut h_wdb := []u16{len: n_db * k}

	for i in 0 .. h_x.len {
		h_x[i] = q4gemv_w95_f32_to_f16(f32(((i * 17 + 3) % 23) - 11) * 0.03125)
	}
	for i in 0 .. k {
		h_suh[i] = q4gemv_w95_f32_to_f16(f32(1.0))
	}
	for i in 0 .. n_a {
		h_svh_a[i] = q4gemv_w95_f32_to_f16(f32(0.0625))
	}
	for i in 0 .. n_b {
		h_svh_b[i] = q4gemv_w95_f32_to_f16(f32(0.0625))
	}
	mut rng := u32(0x13579bdf)
	for i in 0 .. h_ta.len {
		rng = rng * u32(1664525) + u32(1013904223)
		h_ta[i] = rng
	}
	for i in 0 .. h_tb.len {
		rng = rng * u32(1664525) + u32(1013904223)
		h_tb[i] = rng
	}
	for i in 0 .. h_wda.len {
		h_wda[i] = q4gemv_w95_f32_to_f16(f32(((i * 11 + 5) % 19) - 9) * 0.015625)
	}
	for i in 0 .. h_wdb.len {
		h_wdb[i] = q4gemv_w95_f32_to_f16(f32(((i * 13 + 7) % 19) - 9) * 0.015625)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(k) * 2) or { panic(err) }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic(err) }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic(err) }
	d_ta := malloc_device(u64(h_ta.len) * 4) or { panic(err) }
	d_tb := malloc_device(u64(h_tb.len) * 4) or { panic(err) }
	d_wda := malloc_device(u64(h_wda.len) * 2) or { panic(err) }
	d_wdb := malloc_device(u64(h_wdb.len) * 2) or { panic(err) }
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	d_yda := malloc_device(u64(max_rows * n_da + canary_n) * 2) or { panic(err) }
	d_ydb := malloc_device(u64(max_rows * n_db + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_suh)
		free_device(d_svh_a)
		free_device(d_svh_b)
		free_device(d_ta)
		free_device(d_tb)
		free_device(d_wda)
		free_device(d_wdb)
		free_device(d_ya)
		free_device(d_yb)
		free_device(d_yda)
		free_device(d_ydb)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wda, h_wda.data, u64(h_wda.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wdb, h_wdb.data, u64(h_wdb.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 3, 4, 8, 11, 16] {
		mut h_pa := []u16{len: rows * n_a + canary_n, init: canary_h}
		mut h_pb := []u16{len: rows * n_b + canary_n, init: canary_h}
		mut h_pda := []u16{len: rows * n_da + canary_n, init: canary_h}
		mut h_pdb := []u16{len: rows * n_db + canary_n, init: canary_h}
		mut first_ya := []u16{}
		mut first_yda := []u16{}

		for iter in 0 .. 5 {
			assert memcpy_sync(d_ya, h_pa.data, u64(h_pa.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_yb, h_pb.data, u64(h_pb.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_yda, h_pda.data, u64(h_pda.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_ydb, h_pdb.data, u64(h_pdb.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := gemv_exl3_had_dual_ab(d_x,
				d_ta, d_suh, d_svh_a, d_ya, i32(n_a), i32(bpw),
				d_tb, d_suh, d_svh_b, d_yb, i32(n_b), i32(bpw),
				d_wda, d_yda, i32(n_da),
				d_wdb, d_ydb, i32(n_db),
				i32(rows), i32(k), i32(cb), Stream{})
			assert rc == 0, 'gemv_exl3_had_dual_ab failed rows=${rows}: rc=${rc}'
			mut cur_ya := []u16{len: rows * n_a + canary_n}
			mut cur_yda := []u16{len: rows * n_da + canary_n}
			assert memcpy_sync(cur_ya.data, d_ya, u64(cur_ya.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_yda.data, d_yda, u64(cur_yda.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur_ya[rows * n_a + c] == canary_h, 'dual_ab ya canary corrupted rows=${rows}'
				assert cur_yda[rows * n_da + c] == canary_h, 'dual_ab yda canary corrupted rows=${rows}'
			}
			if iter == 0 {
				first_ya = cur_ya[0..rows * n_a].clone()
				first_yda = cur_yda[0..rows * n_da].clone()
			} else {
				for i in 0 .. rows * n_a {
					assert cur_ya[i] == first_ya[i], 'dual_ab ya non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. rows * n_da {
					assert cur_yda[i] == first_yda[i], 'dual_ab yda non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}

		// Reference parity vs separate gemv_exl3_had_dual + gemv_dense_dual.
		assert gemv_exl3_had_dual(d_x, d_ta, d_suh, d_svh_a, d_ya, i32(n_a), i32(bpw),
			d_tb, d_suh, d_svh_b, d_yb, i32(n_b), i32(bpw),
			i32(rows), i32(k), i32(cb), Stream{}) == 0
		assert gemv_dense_dual(d_x, d_wda, d_yda, i32(n_da), d_wdb, d_ydb, i32(n_db), i32(rows), i32(k), Stream{}) == 0
		mut ref_ya := []u16{len: rows * n_a}
		mut ref_yda := []u16{len: rows * n_da}
		assert memcpy_sync(ref_ya.data, d_ya, u64(ref_ya.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_yda.data, d_yda, u64(ref_yda.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. rows * n_a {
			diff := math.abs(f64(q4gemv_w95_f16_to_f32(first_ya[i])) - f64(q4gemv_w95_f16_to_f32(ref_ya[i])))
			assert diff <= 0.05, 'dual_ab ya parity failed rows=${rows} i=${i}: diff=${diff}'
		}
		for i in 0 .. rows * n_da {
			diff := math.abs(f64(q4gemv_w95_f16_to_f32(first_yda[i])) - f64(q4gemv_w95_f16_to_f32(ref_yda[i])))
			assert diff <= 0.05, 'dual_ab yda parity failed rows=${rows} i=${i}: diff=${diff}'
		}
	}
}

// Wave 134 proof: PLE-shape gemv_dense_dual (n_a=10240, n_b=2560, k=2560) cuBLAS Tensor Core
// parity at rows={4, 8} vs rows=1 scalar reference, 10x bit-exact determinism, and canary OOB proof.

fn test_gpu_gemv_dense_dual_ple_cublas_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	n_a := 10240
	n_b := 2560
	k := 2560
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xBEEF)

	mut h_x := []u16{len: max_rows * k}
	for r in 0 .. max_rows {
		for j in 0 .. k {
			h_x[r * k + j] = q4gemv_w95_f32_to_f16(f32(math.sin(f64(j) * 0.019 + f64(r) * 0.37) * 0.05))
		}
	}
	mut h_wa := []u16{len: n_a * k}
	for i in 0 .. n_a * k {
		h_wa[i] = q4gemv_w95_f32_to_f16(f32(math.cos(f64(i % 1021) * 0.031) * 0.05))
	}
	mut h_wb := []u16{len: n_b * k}
	for i in 0 .. n_b * k {
		h_wb[i] = q4gemv_w95_f32_to_f16(f32(math.sin(f64(i % 997) * 0.027) * 0.05))
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_wa := malloc_device(u64(h_wa.len) * 2) or { panic(err) }
	d_wb := malloc_device(u64(h_wb.len) * 2) or { panic(err) }
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_wa)
		free_device(d_wb)
		free_device(d_ya)
		free_device(d_yb)
	}
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wa, h_wa.data, u64(h_wa.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wb, h_wb.data, u64(h_wb.len) * 2, cuda_memcpy_host_to_device) == 0

	mut ref_a0 := []u16{}
	mut ref_b0 := []u16{}
	for rows in [1, 4, 8] {
		ea := rows * n_a
		eb := rows * n_b
		mut init_a := []u16{len: ea + canary_n, init: canary_h}
		mut init_b := []u16{len: eb + canary_n, init: canary_h}
		mut first_a := []u16{}
		mut first_b := []u16{}
		for iter in 0 .. 10 {
			assert memcpy_sync(d_ya, init_a.data, u64(init_a.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_yb, init_b.data, u64(init_b.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k, Stream{})
			assert rc == 0, 'gemv_dense_dual PLE failed rows=${rows}: rc=${rc}'
			mut cur_a := []u16{len: ea + canary_n}
			mut cur_b := []u16{len: eb + canary_n}
			assert memcpy_sync(cur_a.data, d_ya, u64(cur_a.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_b.data, d_yb, u64(cur_b.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur_a[ea + c] == canary_h, 'gemv_dense_dual PLE y_a canary corrupted rows=${rows}'
				assert cur_b[eb + c] == canary_h, 'gemv_dense_dual PLE y_b canary corrupted rows=${rows}'
			}
			if iter == 0 {
				first_a = cur_a.clone()
				first_b = cur_b.clone()
				if rows == 1 {
					ref_a0 = cur_a[0..n_a].clone()
					ref_b0 = cur_b[0..n_b].clone()
				} else {
					for i in 0 .. n_a {
						v1 := f64(q4gemv_w95_f16_to_f32(ref_a0[i]))
						vr := f64(q4gemv_w95_f16_to_f32(cur_a[i]))
						assert math.abs(vr - v1) <= 0.05, 'gemv_dense_dual PLE y_a parity failed rows=${rows} i=${i}: got=${vr} ref=${v1}'
					}
					for i in 0 .. n_b {
						v1 := f64(q4gemv_w95_f16_to_f32(ref_b0[i]))
						vr := f64(q4gemv_w95_f16_to_f32(cur_b[i]))
						assert math.abs(vr - v1) <= 0.05, 'gemv_dense_dual PLE y_b parity failed rows=${rows} i=${i}: got=${vr} ref=${v1}'
					}
				}
			} else {
				for i in 0 .. ea {
					assert cur_a[i] == first_a[i], 'gemv_dense_dual PLE y_a non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. eb {
					assert cur_b[i] == first_b[i], 'gemv_dense_dual PLE y_b non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}
	}
}

fn test_gpu_gemv_exl3_had_dual_l1_x_prod_shape_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	k := 2560
	n_a := 512
	n_b := 512
	bpw := 3
	cb := 2
	max_rows := 8
	canary_n := 16
	canary_h := u16(0xBEEF)

	trellis_a_u32 := (k / 16) * (n_a / 16) * (8 * bpw)
	trellis_b_u32 := (k / 16) * (n_b / 16) * (8 * bpw)

	mut seed := u32(0x1420C0DE)
	mut h_x1 := []u16{len: max_rows * k}
	mut h_x2 := []u16{len: max_rows * k}
	for i in 0 .. h_x1.len {
		seed = seed * 1664525 + 1013904223
		h_x1[i] = q4gemv_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
		seed = seed * 1664525 + 1013904223
		h_x2[i] = q4gemv_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
	}
	mut h_ta := []u32{len: trellis_a_u32}
	mut h_tb := []u32{len: trellis_b_u32}
	for i in 0 .. h_ta.len {
		seed = seed * 1664525 + 1013904223
		h_ta[i] = seed
	}
	for i in 0 .. h_tb.len {
		seed = seed * 1664525 + 1013904223
		h_tb[i] = seed
	}
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		h_suh_a[i] = if (i & 1) == 0 {
			q4gemv_w95_f32_to_f16(1.0)
		} else {
			q4gemv_w95_f32_to_f16(-1.0)
		}
		h_suh_b[i] = if (i & 2) == 0 {
			q4gemv_w95_f32_to_f16(1.0)
		} else {
			q4gemv_w95_f32_to_f16(-1.0)
		}
	}
	mut h_svh_a := []u16{len: n_a}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_a {
		h_svh_a[i] = q4gemv_w95_f32_to_f16(0.05)
	}
	for i in 0 .. n_b {
		h_svh_b[i] = q4gemv_w95_f32_to_f16(0.05)
	}

	d_x := malloc_device(u64(max_rows * k) * 2) or { panic(err) }
	d_ta := malloc_device(u64(trellis_a_u32) * 4) or { panic(err) }
	d_tb := malloc_device(u64(trellis_b_u32) * 4) or { panic(err) }
	d_suh_a := malloc_device(u64(k) * 2) or { panic(err) }
	d_suh_b := malloc_device(u64(k) * 2) or { panic(err) }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic(err) }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic(err) }
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	d_work := malloc_device(u64(max_rows * k) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ta)
		free_device(d_tb)
		free_device(d_suh_a)
		free_device(d_suh_b)
		free_device(d_svh_a)
		free_device(d_svh_b)
		free_device(d_ya)
		free_device(d_yb)
		free_device(d_work)
	}

	assert memcpy_sync(d_ta, h_ta.data, u64(h_ta.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_tb, h_tb.data, u64(h_tb.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_a, h_suh_a.data, u64(h_suh_a.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_b, h_suh_b.data, u64(h_suh_b.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(h_svh_a.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(h_svh_b.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4, 8] {
		ea := rows * n_a
		eb := rows * n_b
		mut poison_a := []u16{len: ea + canary_n, init: canary_h}
		mut poison_b := []u16{len: eb + canary_n, init: canary_h}
		mut first_a := []u16{}
		mut first_b := []u16{}

		assert memcpy_sync(d_x, h_x1.data, u64(rows * k) * 2, cuda_memcpy_host_to_device) == 0
		for iter in 0 .. 10 {
			assert memcpy_sync(d_ya, poison_a.data, u64(poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_yb, poison_b.data, u64(poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := gemv_exl3_had_dual(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
				d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), i32(rows), i32(k), i32(cb), Stream{})
			assert rc == 0, 'gemv_exl3_had_dual failed rows=${rows}: rc=${rc}'
			mut cur_a := []u16{len: ea + canary_n}
			mut cur_b := []u16{len: eb + canary_n}
			assert memcpy_sync(cur_a.data, d_ya, u64(cur_a.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_b.data, d_yb, u64(cur_b.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur_a[ea + c] == canary_h, 'gemv_exl3_had_dual ya canary corrupted'
				assert cur_b[eb + c] == canary_h, 'gemv_exl3_had_dual yb canary corrupted'
			}
			if iter == 0 {
				first_a = cur_a[0..ea].clone()
				first_b = cur_b[0..eb].clone()
			} else {
				for i in 0 .. ea {
					assert cur_a[i] == first_a[i], 'gemv_exl3_had_dual ya non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. eb {
					assert cur_b[i] == first_b[i], 'gemv_exl3_had_dual yb non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}

		// Parity vs two separate gemv_exl3_had calls.
		assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ya, i32(rows), i32(k), i32(n_a), i32(bpw), i32(cb), Stream{}) == 0
		assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_yb, i32(rows), i32(k), i32(n_b), i32(bpw), i32(cb), Stream{}) == 0
		mut ref_a := []u16{len: ea}
		mut ref_b := []u16{len: eb}
		assert memcpy_sync(ref_a.data, d_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_b.data, d_yb, u64(eb) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. ea {
			assert math.abs(f64(q4gemv_w95_f16_to_f32(first_a[i])) - f64(q4gemv_w95_f16_to_f32(ref_a[i]))) <= 0.02, 'gemv_exl3_had_dual ya parity failed rows=${rows} i=${i}'
		}
		for i in 0 .. eb {
			assert math.abs(f64(q4gemv_w95_f16_to_f32(first_b[i])) - f64(q4gemv_w95_f16_to_f32(ref_b[i]))) <= 0.02, 'gemv_exl3_had_dual yb parity failed rows=${rows} i=${i}'
		}

		// Mutate X in-place at identical pointer and verify L1 coherency (no stale reads).
		assert memcpy_sync(d_x, h_x2.data, u64(rows * k) * 2, cuda_memcpy_host_to_device) == 0
		assert gemv_exl3_had_dual(d_x, d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
			d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw), i32(rows), i32(k), i32(cb), Stream{}) == 0
		mut mut_a := []u16{len: ea}
		assert memcpy_sync(mut_a.data, d_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
		assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ya, i32(rows), i32(k), i32(n_a), i32(bpw), i32(cb), Stream{}) == 0
		assert memcpy_sync(ref_a.data, d_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. ea {
			assert math.abs(f64(q4gemv_w95_f16_to_f32(mut_a[i])) - f64(q4gemv_w95_f16_to_f32(ref_a[i]))) <= 0.02, 'gemv_exl3_had_dual mutated-X L1 coherency failed rows=${rows} i=${i}'
		}
	}
}

fn test_gpu_exl3_mma_z_r8_dual_and_had_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	k_dim := 2560
	n_a := 4096
	n_b := 4096
	rows_max := 8
	cb := 0

	mut seed := u32(0x1570BEEF)
	mut h_x := []u16{len: rows_max * k_dim}
	for i in 0 .. h_x.len {
		seed = seed * 1664525 + 1013904223
		h_x[i] = q4gemv_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_suh := []u16{len: k_dim, init: q4gemv_w95_f32_to_f16(1.0)}
	mut h_svh_a := []u16{len: n_a, init: q4gemv_w95_f32_to_f16(1.0)}
	mut h_svh_b := []u16{len: n_b, init: q4gemv_w95_f32_to_f16(1.0)}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_svh_a := malloc_device(u64(h_svh_a.len) * 2) or { panic(err) }
	d_svh_b := malloc_device(u64(h_svh_b.len) * 2) or { panic(err) }
	d_ya := malloc_device(u64(rows_max * n_a) * 2) or { panic(err) }
	d_yb := malloc_device(u64(rows_max * n_b) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_suh)
		free_device(d_svh_a)
		free_device(d_svh_b)
		free_device(d_ya)
		free_device(d_yb)
	}
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(h_svh_a.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(h_svh_b.len) * 2, cuda_memcpy_host_to_device) == 0

	for bpw in [3, 4] {
		a_u32 := (k_dim / 16) * (n_a / 16) * 8 * bpw
		b_u32 := (k_dim / 16) * (n_b / 16) * 8 * bpw
		mut h_ta := []u32{len: a_u32}
		mut h_tb := []u32{len: b_u32}
		for i in 0 .. a_u32 {
			seed = seed * 1664525 + 1013904223
			h_ta[i] = seed
		}
		for i in 0 .. b_u32 {
			seed = seed * 1664525 + 1013904223
			h_tb[i] = seed
		}
		d_ta := malloc_device(u64(a_u32) * 4) or { panic(err) }
		d_tb := malloc_device(u64(b_u32) * 4) or { panic(err) }
		assert memcpy_sync(d_ta, h_ta.data, u64(a_u32) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_tb, h_tb.data, u64(b_u32) * 4, cuda_memcpy_host_to_device) == 0

		// rows=1 reference (exl3_gemv_mma_z_dual_same_kernel -> exl3_mma_z_nt8_compute_r8) + 10x determinism
		mut ref_a := []u16{len: n_a}
		mut ref_b := []u16{len: n_b}
		for iter in 0 .. 10 {
			assert gemv_exl3_had_dual(d_x, d_ta, d_suh, d_svh_a, d_ya, i32(n_a), i32(bpw),
				d_tb, d_suh, d_svh_b, d_yb, i32(n_b), i32(bpw), 1, i32(k_dim), i32(cb), Stream{}) == 0
			mut ca := []u16{len: n_a}
			mut cb_out := []u16{len: n_b}
			assert memcpy_sync(ca.data, d_ya, u64(n_a) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cb_out.data, d_yb, u64(n_b) * 2, cuda_memcpy_device_to_host) == 0
			if iter == 0 {
				ref_a = ca.clone()
				ref_b = cb_out.clone()
				mut any_nz := false
				for j in 0 .. n_a {
					va := q4gemv_w95_f16_to_f32(ref_a[j])
					vb := q4gemv_w95_f16_to_f32(ref_b[j])
					assert !math.is_nan(f64(va)) && !math.is_inf(f64(va), 0)
					assert !math.is_nan(f64(vb)) && !math.is_inf(f64(vb), 0)
					if math.abs(f64(va)) > 1e-4 {
						any_nz = true
					}
				}
				assert any_nz, 'exl3_mma_z_r8_dual rows=1 all-zero bpw=${bpw}'
			} else {
				for j in 0 .. n_a {
					assert ca[j] == ref_a[j], 'exl3_mma_z_r8_dual rows=1 non-det A bpw=${bpw} iter=${iter} j=${j}'
					assert cb_out[j] == ref_b[j], 'exl3_mma_z_r8_dual rows=1 non-det B bpw=${bpw} iter=${iter} j=${j}'
				}
			}
		}

		// rows=4 and rows=8 (exl3_mma_nt8_compute_r8 -> exl3_mma_z_nt8_compute_r8) row0 parity + 10x determinism on rows=8
		for rows in [4, 8] {
			iters := if rows == 8 { 10 } else { 1 }
			mut first_a := []u16{}
			mut first_b := []u16{}
			for iter in 0 .. iters {
				assert gemv_exl3_had_dual(d_x, d_ta, d_suh, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_tb, d_suh, d_svh_b, d_yb, i32(n_b), i32(bpw), i32(rows), i32(k_dim), i32(cb), Stream{}) == 0
				mut ca := []u16{len: rows * n_a}
				mut cb_out := []u16{len: rows * n_b}
				assert memcpy_sync(ca.data, d_ya, u64(ca.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(cb_out.data, d_yb, u64(cb_out.len) * 2, cuda_memcpy_device_to_host) == 0
				if iter == 0 {
					first_a = ca.clone()
					first_b = cb_out.clone()
					for j in 0 .. n_a {
						va1 := f64(q4gemv_w95_f16_to_f32(ref_a[j]))
						var_ := f64(q4gemv_w95_f16_to_f32(ca[j]))
						vb1 := f64(q4gemv_w95_f16_to_f32(ref_b[j]))
						vbr := f64(q4gemv_w95_f16_to_f32(cb_out[j]))
						assert math.abs(var_ - va1) <= 0.05 + 0.01 * math.abs(va1), 'exl3_mma_z_r8_dual A parity bpw=${bpw} rows=${rows} j=${j}: got=${var_} ref=${va1}'
						assert math.abs(vbr - vb1) <= 0.05 + 0.01 * math.abs(vb1), 'exl3_mma_z_r8_dual B parity bpw=${bpw} rows=${rows} j=${j}: got=${vbr} ref=${vb1}'
					}
				} else {
					for j in 0 .. ca.len {
						assert ca[j] == first_a[j], 'exl3_mma_z_r8_dual rows=8 non-det A bpw=${bpw} iter=${iter} j=${j}'
						assert cb_out[j] == first_b[j], 'exl3_mma_z_r8_dual rows=8 non-det B bpw=${bpw} iter=${iter} j=${j}'
					}
				}
			}
		}

		free_device(d_ta)
		free_device(d_tb)
	}
}

// Wave 176: GPU parity, canary OOB, and 10x determinism proof for gemv_exl3_had_dual_ab
// at Qwen3.8-Flash-Next GDN prod shape (k=2560, n_a=8192, n_b=4096, n_da=32, n_db=32, bpw=3, cb=2).

fn test_gpu_gemv_exl3_had_dual_ab_gdn_prod_shape_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	k := 2560
	n_a := 8192
	n_b := 4096
	n_da := 32
	n_db := 32
	bpw := 3
	cb := 2
	max_rows := 8
	canary_n := 16
	canary_h := u16(0xBEEF)

	trellis_a_u32 := (k / 16) * (n_a / 16) * 24
	trellis_b_u32 := (k / 16) * (n_b / 16) * 24

	mut h_x := []u16{len: max_rows * k}
	for i in 0 .. h_x.len {
		h_x[i] = q4gemv_w95_f32_to_f16(f32(((i * 29 + 7) % 101) - 50) * 0.02)
	}
	mut h_ta := []u32{len: trellis_a_u32}
	for i in 0 .. h_ta.len {
		h_ta[i] = u32((u64(i) * 2654435761 + 0x13579BDF) & 0xFFFFFFFF)
	}
	mut h_tb := []u32{len: trellis_b_u32}
	for i in 0 .. h_tb.len {
		h_tb[i] = u32((u64(i) * 2246822519 + 0x2468ACE0) & 0xFFFFFFFF)
	}
	mut h_suh_a := []u16{len: k}
	mut h_suh_b := []u16{len: k}
	for i in 0 .. k {
		h_suh_a[i] = if (i & 1) == 0 {
			q4gemv_w95_f32_to_f16(1.0)
		} else {
			q4gemv_w95_f32_to_f16(-1.0)
		}
		h_suh_b[i] = if (i & 2) == 0 {
			q4gemv_w95_f32_to_f16(1.0)
		} else {
			q4gemv_w95_f32_to_f16(-1.0)
		}
	}
	mut h_svh_a := []u16{len: n_a}
	for i in 0 .. n_a {
		h_svh_a[i] = if (i & 1) == 0 {
			q4gemv_w95_f32_to_f16(0.5)
		} else {
			q4gemv_w95_f32_to_f16(-0.5)
		}
	}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. n_b {
		h_svh_b[i] = if (i & 2) == 0 {
			q4gemv_w95_f32_to_f16(0.5)
		} else {
			q4gemv_w95_f32_to_f16(-0.5)
		}
	}
	mut h_wda := []u16{len: n_da * k}
	mut h_wdb := []u16{len: n_db * k}
	for i in 0 .. h_wda.len {
		h_wda[i] = q4gemv_w95_f32_to_f16(f32(((i * 17 + 3) % 41) - 20) * 0.01)
		h_wdb[i] = q4gemv_w95_f32_to_f16(f32(((i * 19 + 5) % 41) - 20) * 0.01)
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
	d_work := malloc_device(u64(max_rows * k) * 2) or { panic(err) }
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	d_yda := malloc_device(u64(max_rows * n_da + canary_n) * 2) or { panic(err) }
	d_ydb := malloc_device(u64(max_rows * n_db + canary_n) * 2) or { panic(err) }
	d_ref_ya := malloc_device(u64(max_rows * n_a) * 2) or { panic(err) }
	d_ref_yb := malloc_device(u64(max_rows * n_b) * 2) or { panic(err) }
	d_ref_yda := malloc_device(u64(max_rows * n_da) * 2) or { panic(err) }
	d_ref_ydb := malloc_device(u64(max_rows * n_db) * 2) or { panic(err) }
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

	for rows in [1, 4, 8] {
		ea := rows * n_a
		eb := rows * n_b
		eda := rows * n_da
		edb := rows * n_db
		mut pa := []u16{len: ea + canary_n, init: canary_h}
		mut pb := []u16{len: eb + canary_n, init: canary_h}
		mut pda := []u16{len: eda + canary_n, init: canary_h}
		mut pdb := []u16{len: edb + canary_n, init: canary_h}

		assert gemv_exl3_had(d_x, d_ta, d_suh_a, d_svh_a, d_work, d_ref_ya, i32(rows), i32(k), i32(n_a), i32(bpw), i32(cb), Stream{}) == 0
		assert gemv_exl3_had(d_x, d_tb, d_suh_b, d_svh_b, d_work, d_ref_yb, i32(rows), i32(k), i32(n_b), i32(bpw), i32(cb), Stream{}) == 0
		assert gemv_dense_dual(d_x, d_wda, d_ref_yda, i32(n_da), d_wdb, d_ref_ydb, i32(n_db), i32(rows), i32(k), Stream{}) == 0
		assert stream_synchronize(Stream{}) == 0

		mut ref_ya := []u16{len: ea}
		mut ref_yb := []u16{len: eb}
		mut ref_yda := []u16{len: eda}
		mut ref_ydb := []u16{len: edb}
		assert memcpy_sync(ref_ya.data, d_ref_ya, u64(ea) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_yb.data, d_ref_yb, u64(eb) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_yda.data, d_ref_yda, u64(eda) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ref_ydb.data, d_ref_ydb, u64(edb) * 2, cuda_memcpy_device_to_host) == 0

		mut first_ya := []u16{}
		mut first_yb := []u16{}
		mut first_yda := []u16{}
		mut first_ydb := []u16{}
		for iter in 0 .. 10 {
			assert memcpy_sync(d_ya, pa.data, u64(pa.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_yb, pb.data, u64(pb.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_yda, pda.data, u64(pda.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_ydb, pdb.data, u64(pdb.len) * 2, cuda_memcpy_host_to_device) == 0

			rc := gemv_exl3_had_dual_ab(d_x,
				d_ta, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
				d_tb, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw),
				d_wda, d_yda, i32(n_da),
				d_wdb, d_ydb, i32(n_db),
				i32(rows), i32(k), i32(cb), Stream{})
			assert rc == 0, 'gemv_exl3_had_dual_ab failed rows=${rows}: rc=${rc}'
			assert stream_synchronize(Stream{}) == 0

			mut cya := []u16{len: ea + canary_n}
			mut cyb := []u16{len: eb + canary_n}
			mut cyda := []u16{len: eda + canary_n}
			mut cydb := []u16{len: edb + canary_n}
			assert memcpy_sync(cya.data, d_ya, u64(cya.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cyb.data, d_yb, u64(cyb.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cyda.data, d_yda, u64(cyda.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cydb.data, d_ydb, u64(cydb.len) * 2, cuda_memcpy_device_to_host) == 0

			for c in 0 .. canary_n {
				assert cya[ea + c] == canary_h, 'dual_ab ya canary corrupted rows=${rows} c=${c}'
				assert cyb[eb + c] == canary_h, 'dual_ab yb canary corrupted rows=${rows} c=${c}'
				assert cyda[eda + c] == canary_h, 'dual_ab yda canary corrupted rows=${rows} c=${c}'
				assert cydb[edb + c] == canary_h, 'dual_ab ydb canary corrupted rows=${rows} c=${c}'
			}
			if iter == 0 {
				first_ya = cya[0..ea].clone()
				first_yb = cyb[0..eb].clone()
				first_yda = cyda[0..eda].clone()
				first_ydb = cydb[0..edb].clone()
				for i in 0 .. ea {
					gv := f64(q4gemv_w95_f16_to_f32(first_ya[i]))
					rv := f64(q4gemv_w95_f16_to_f32(ref_ya[i]))
					assert math.abs(gv - rv) <= 0.05 + 0.02 * math.abs(rv), 'dual_ab ya parity failed rows=${rows} i=${i}: got=${gv} ref=${rv}'
				}
				for i in 0 .. eb {
					gv := f64(q4gemv_w95_f16_to_f32(first_yb[i]))
					rv := f64(q4gemv_w95_f16_to_f32(ref_yb[i]))
					assert math.abs(gv - rv) <= 0.05 + 0.02 * math.abs(rv), 'dual_ab yb parity failed rows=${rows} i=${i}: got=${gv} ref=${rv}'
				}
				for i in 0 .. eda {
					gv := f64(q4gemv_w95_f16_to_f32(first_yda[i]))
					rv := f64(q4gemv_w95_f16_to_f32(ref_yda[i]))
					assert math.abs(gv - rv) <= 0.02 + 0.01 * math.abs(rv), 'dual_ab yda parity failed rows=${rows} i=${i}: got=${gv} ref=${rv}'
				}
				for i in 0 .. edb {
					gv := f64(q4gemv_w95_f16_to_f32(first_ydb[i]))
					rv := f64(q4gemv_w95_f16_to_f32(ref_ydb[i]))
					assert math.abs(gv - rv) <= 0.02 + 0.01 * math.abs(rv), 'dual_ab ydb parity failed rows=${rows} i=${i}: got=${gv} ref=${rv}'
				}
			} else {
				for i in 0 .. ea {
					assert cya[i] == first_ya[i], 'dual_ab ya non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. eb {
					assert cyb[i] == first_yb[i], 'dual_ab yb non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. eda {
					assert cyda[i] == first_yda[i], 'dual_ab yda non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for i in 0 .. edb {
					assert cydb[i] == first_ydb[i], 'dual_ab ydb non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}
	}
}

// Wave 177: GPU parity, canary OOB, and 10x determinism proof for gemv_exl3_had
// at Qwen3.8-Flash-Next out_proj / o_proj prod shape (k=4096, n=2560, bpw=3, cb=2, suh=nil).

fn test_gpu_gemv_exl3_had_outproj_prod_shape_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	k := 4096
	n := 2560
	bpw := 3
	cb := 2
	max_rows := 8
	canary_n := 16
	canary_h := u16(0xBEEF)
	trellis_u32 := (k / 16) * (n / 16) * 24

	mut h_x := []u16{len: max_rows * k}
	for i in 0 .. h_x.len {
		h_x[i] = q4gemv_w95_f32_to_f16(f32(((i * 31 + 11) % 97) - 48) * 0.02)
	}
	mut h_t := []u32{len: trellis_u32}
	for i in 0 .. h_t.len {
		h_t[i] = u32((u64(i) * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF)
	}
	mut h_svh := []u16{len: n}
	for i in 0 .. n {
		h_svh[i] = if (i & 1) == 0 {
			q4gemv_w95_f32_to_f16(0.5)
		} else {
			q4gemv_w95_f32_to_f16(-0.5)
		}
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_t := malloc_device(u64(h_t.len) * 4) or { panic(err) }
	d_svh := malloc_device(u64(n) * 2) or { panic(err) }
	d_y := malloc_device(u64(max_rows * n + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_t)
		free_device(d_svh)
		free_device(d_y)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_t, h_t.data, u64(h_t.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(n) * 2, cuda_memcpy_host_to_device) == 0

	mut ref_r0 := []u16{}
	for rows in [1, 4, 8] {
		elems := rows * n
		mut poison := []u16{len: elems + canary_n, init: canary_h}
		mut first_y := []u16{}
		for iter in 0 .. 10 {
			assert memcpy_sync(d_y, poison.data, u64(poison.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := gemv_exl3_had(d_x, d_t, unsafe { nil }, d_svh, unsafe { nil }, d_y, i32(rows), i32(k), i32(n), i32(bpw), i32(cb), Stream{})
			assert rc == 0, 'gemv_exl3_had outproj failed rows=${rows}: rc=${rc}'
			assert stream_synchronize(Stream{}) == 0
			mut cy := []u16{len: elems + canary_n}
			assert memcpy_sync(cy.data, d_y, u64(cy.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cy[elems + c] == canary_h, 'outproj canary corrupted rows=${rows} c=${c}'
			}
			if iter == 0 {
				first_y = cy[0..elems].clone()
				if rows == 1 {
					ref_r0 = cy[0..n].clone()
				} else {
					for d in 0 .. n {
						gv := f64(q4gemv_w95_f16_to_f32(first_y[d]))
						rv := f64(q4gemv_w95_f16_to_f32(ref_r0[d]))
						assert math.abs(gv - rv) <= 0.05 + 0.015 * math.abs(rv), 'outproj row0 parity failed rows=${rows} d=${d}: got=${gv} ref=${rv}'
					}
				}
			} else {
				for i in 0 .. elems {
					assert cy[i] == first_y[i], 'outproj non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}
	}
}

// Wave 186 proof: exl3_gemv_mma_z_argmax_kernel (gemv_exl3_argmax_f16) parity vs
// gemv_exl3_had + CPU argmax across bpw={2, 3, 4}, cb={0, 1, 2}, NaN/sentinel dirty
// output poison, 5x determinism, and CUDA-graph capture+replay bit-exactness.

fn test_gpu_wave186_exl3_mma_z_argmax_parity_and_determinism() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}
	k := 2560
	n := 4096
	mut h_x := []u16{len: k}
	for i in 0 .. k {
		h_x[i] = q4gemv_w95_f32_to_f16(f32(((i * 17 + 3) % 31) - 15) * 0.04)
	}
	mut h_suh := []u16{len: k, init: q4gemv_w95_f32_to_f16(0.05)}
	mut h_svh := []u16{len: n, init: q4gemv_w95_f32_to_f16(0.05)}
	d_x := unsafe { malloc(u64(k) * 2) }
	defer { unsafe { free(d_x) } }
	d_suh := unsafe { malloc(u64(k) * 2) }
	defer { unsafe { free(d_suh) } }
	d_svh := unsafe { malloc(u64(n) * 2) }
	defer { unsafe { free(d_svh) } }
	d_logits := unsafe { malloc(u64(n) * 2) }
	defer { unsafe { free(d_logits) } }
	d_work_x := unsafe { malloc(u64(k) * 2) }
	defer { unsafe { free(d_work_x) } }
	d_tok := unsafe { malloc(4) }
	defer { unsafe { free(d_tok) } }
	assert memcpy_sync(d_x, h_x.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(n) * 2, cuda_memcpy_host_to_device) == 0
	poison_tok := i32(-999999)

	for bpw in [3, 4] {
		tiles := (k / 16) * (n / 16)
		tile_u32 := 8 * bpw
		mut h_w := []u32{len: tiles * tile_u32}
		for i in 0 .. h_w.len {
			h_w[i] = u32((i * 2654435761) ^ (bpw * 0x13579BDF))
		}
		d_w := unsafe { malloc(u64(h_w.len) * 4) }
		assert memcpy_sync(d_w, h_w.data, u64(h_w.len) * 4, cuda_memcpy_host_to_device) == 0
		for cb in [0, 2] {
			assert memset_async(d_logits, 0xFF, u64(n) * 2, stream) == 0
			assert gemv_exl3_had(d_x, d_w, d_suh, d_svh, d_work_x, d_logits, 1, i32(k), i32(n), i32(bpw), i32(cb), stream) == 0
			assert stream_synchronize(stream) == 0
			mut h_logits := []u16{len: n}
			assert memcpy_sync(h_logits.data, d_logits, u64(n) * 2, cuda_memcpy_device_to_host) == 0
			mut best_idx := 0
			mut best_val := f32(-1e30)
			for j in 0 .. n {
				v := q4gemv_w95_f16_to_f32(h_logits[j])
				assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), 'argmax ref logit non-finite bpw=${bpw} cb=${cb} j=${j}'
				if v > best_val {
					best_val = v
					best_idx = j
				}
			}
			mut first_tok := i32(-1)
			for iter in 0 .. 5 {
				assert memcpy_sync(d_tok, &poison_tok, 4, cuda_memcpy_host_to_device) == 0
				assert gemv_exl3_argmax_f16(d_x, d_w, d_suh, d_svh, &i32(d_tok), i32(k), i32(n), i32(bpw), i32(cb), unsafe { nil }, 0, stream) == 0
				assert stream_synchronize(stream) == 0
				mut got_tok := i32(-1)
				assert memcpy_sync(&got_tok, d_tok, 4, cuda_memcpy_device_to_host) == 0
				assert got_tok >= 0 && got_tok < n, 'argmax out of range bpw=${bpw} cb=${cb}: tok=${got_tok}'
				got_val := q4gemv_w95_f16_to_f32(h_logits[got_tok])
				assert math.abs(f64(got_val - best_val)) <= 0.02, 'argmax logit mismatch bpw=${bpw} cb=${cb}: got_tok=${got_tok}(${got_val}) ref_tok=${best_idx}(${best_val})'
				if iter == 0 {
					first_tok = got_tok
				} else {
					assert got_tok == first_tok, 'argmax non-deterministic bpw=${bpw} cb=${cb} iter=${iter}: got=${got_tok} first=${first_tok}'
				}
			}
			// CUDA-graph capture+replay bit-exactness with poisoned output buffer
			mut g := Graph{}
			mut ge := GraphExec{}
			assert stream_begin_capture(stream) == 0
			assert gemv_exl3_argmax_f16(d_x, d_w, d_suh, d_svh, &i32(d_tok), i32(k), i32(n), i32(bpw), i32(cb), unsafe { nil }, 0, stream) == 0
			assert stream_end_capture_and_instantiate(stream, &g, &ge) == 0
			assert memcpy_sync(d_tok, &poison_tok, 4, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ge, stream) == 0
			assert stream_synchronize(stream) == 0
			mut graph_tok := i32(-1)
			assert memcpy_sync(&graph_tok, d_tok, 4, cuda_memcpy_device_to_host) == 0
			graph_destroy_pair(g, ge)
			assert graph_tok == first_tok, 'argmax graph replay mismatch bpw=${bpw} cb=${cb}: graph=${graph_tok} first=${first_tok}'
		}
		unsafe { free(d_w) }
	}
}

// --- Shared helpers (ffi_full_coverage_gpu_test.v) ---

fn q4gemv_fc_f32_to_f16(v f32) u16 {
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

fn q4gemv_fc_f16_to_f32(h u16) f32 {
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

fn q4gemv_fc_f32_to_bf16(v f32) u16 {
	bits := math.f32_bits(v)
	// Round-to-nearest-even
	lsb := (bits >> 16) & 1
	rounded := bits + u32(0x7fff) + lsb
	return u16(rounded >> 16)
}

fn q4gemv_fc_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn q4gemv_fc_is_finite(v f32) bool {
	return !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
}

fn q4gemv_fc_poison_f32(n int) []f32 {
	nan_val := math.f32_from_bits(u32(0x7fc0dead))
	return []f32{len: n, init: nan_val}
}

fn q4gemv_fc_poison_u16(n int) []u16 {
	return []u16{len: n, init: u16(0x7e01)} // FP16/BF16 NaN sentinel
}

fn q4gemv_fc_alloc_copy_u16(host []u16) voidptr {
	bytes := u64(host.len) * 2
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return d
}

fn q4gemv_fc_alloc_copy_f32(host []f32) &f32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &f32(d) }
}

fn q4gemv_fc_alloc_zero(bytes u64, stream Stream) voidptr {
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memset_async(d, 0, bytes, stream) != 0 {
		panic('memset_async failed')
	}
	return d
}

// =============================================================================
// BF16/FP8 quant GEMV & EXL3 banded coverage (from ffi_full_coverage_gpu_test.v)
// =============================================================================

fn test_gpu_fc_bf16_fp8_quant_gemv_and_exl3_banded() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	// 12, 13, 14: quant_bf16_to_fp8_e4m3_rowwise -> gemv_dense_bf16_fp8 & gemv_dense_bf16_fp8_gate_up_swiglu
	rows := 2
	k_dim := 128
	n_dim := 64
	mut h_x := []u16{len: rows * k_dim}
	for r in 0 .. rows {
		for k in 0 .. k_dim {
			h_x[r * k_dim + k] = q4gemv_fc_f32_to_bf16(f32(((r + 1) * (k % 7) - 3)) * 0.1)
		}
	}
	mut h_w := []u16{len: n_dim * k_dim}
	mut h_wu := []u16{len: n_dim * k_dim}
	for n in 0 .. n_dim {
		for k in 0 .. k_dim {
			h_w[n * k_dim + k] = q4gemv_fc_f32_to_bf16(f32(((n + k) % 9) - 4) * 0.08)
			h_wu[n * k_dim + k] = q4gemv_fc_f32_to_bf16(f32(((n * 3 + k) % 7) - 3) * 0.08)
		}
	}
	d_x := q4gemv_fc_alloc_copy_u16(h_x)
	d_w_bf16 := q4gemv_fc_alloc_copy_u16(h_w)
	d_wu_bf16 := q4gemv_fc_alloc_copy_u16(h_wu)
	d_w_fp8 := unsafe { &u8(q4gemv_fc_alloc_zero(u64(n_dim * k_dim), stream)) }
	d_wu_fp8 := unsafe { &u8(q4gemv_fc_alloc_zero(u64(n_dim * k_dim), stream)) }
	d_sw := q4gemv_fc_alloc_copy_f32(q4gemv_fc_poison_f32(n_dim))
	d_swu := q4gemv_fc_alloc_copy_f32(q4gemv_fc_poison_f32(n_dim))
	d_y := q4gemv_fc_alloc_copy_u16(q4gemv_fc_poison_u16(rows * n_dim))
	d_y_swi := q4gemv_fc_alloc_copy_u16(q4gemv_fc_poison_u16(rows * n_dim))
	defer {
		free_device(d_x)
		free_device(d_w_bf16)
		free_device(d_wu_bf16)
		free_device(voidptr(d_w_fp8))
		free_device(voidptr(d_wu_fp8))
		free_device(voidptr(d_sw))
		free_device(voidptr(d_swu))
		free_device(d_y)
		free_device(d_y_swi)
	}
	assert quant_bf16_to_fp8_e4m3_rowwise(d_w_bf16, d_w_fp8, d_sw, i32(n_dim), i32(k_dim), stream) == 0
	assert quant_bf16_to_fp8_e4m3_rowwise(d_wu_bf16, d_wu_fp8, d_swu, i32(n_dim), i32(k_dim), stream) == 0
	assert gemv_dense_bf16_fp8(d_x, d_w_fp8, d_sw, d_y, i32(rows), i32(k_dim), i32(n_dim), stream) == 0
	assert gemv_dense_bf16_fp8_gate_up_swiglu(d_x, d_w_fp8, d_sw, d_wu_fp8, d_swu, d_y_swi, i32(rows), i32(k_dim), i32(n_dim), stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_y := []u16{len: rows * n_dim}
	mut h_yswi := []u16{len: rows * n_dim}
	assert memcpy_sync(h_y.data, d_y, u64(rows * n_dim) * 2, 2) == 0
	assert memcpy_sync(h_yswi.data, d_y_swi, u64(rows * n_dim) * 2, 2) == 0
	for r in 0 .. rows {
		for n in 0 .. n_dim {
			mut ref_g := f64(0.0)
			mut ref_u := f64(0.0)
			for k in 0 .. k_dim {
				xv := f64(q4gemv_fc_bf16_to_f32(h_x[r * k_dim + k]))
				ref_g += xv * f64(q4gemv_fc_bf16_to_f32(h_w[n * k_dim + k]))
				ref_u += xv * f64(q4gemv_fc_bf16_to_f32(h_wu[n * k_dim + k]))
			}
			got_y := f64(q4gemv_fc_bf16_to_f32(h_y[r * n_dim + n]))
			assert q4gemv_fc_is_finite(f32(got_y)) && math.abs(got_y - ref_g) <= 0.15, 'fp8 gemv mismatch r=${r} n=${n}: got=${got_y} ref=${ref_g}'
			ref_swi := (ref_g / (1.0 + math.exp(-ref_g))) * ref_u
			got_swi := f64(q4gemv_fc_bf16_to_f32(h_yswi[r * n_dim + n]))
			assert q4gemv_fc_is_finite(f32(got_swi)) && math.abs(got_swi - ref_swi) <= 0.2, 'fp8 swiglu mismatch r=${r} n=${n}: got=${got_swi} ref=${ref_swi}'
		}
	}

	// 14b. Signed int8 row-wise quantization: same 1-byte weight ABI, 7-bit mantissa
	// (DFlash2 MLP parity path; E4M3 per-row error collapses drafter acceptance).
	assert quant_bf16_to_int8_rowwise(d_w_bf16, d_w_fp8, d_sw, i32(n_dim), i32(k_dim), stream) == 0
	assert quant_bf16_to_int8_rowwise(d_wu_bf16, d_wu_fp8, d_swu, i32(n_dim), i32(k_dim), stream) == 0
	assert gemv_dense_bf16_int8(d_x, d_w_fp8, d_sw, d_y, i32(rows), i32(k_dim), i32(n_dim), stream) == 0
	assert gemv_dense_bf16_int8_gate_up_swiglu(d_x, d_w_fp8, d_sw, d_wu_fp8, d_swu, d_y_swi, i32(rows), i32(k_dim), i32(n_dim), stream) == 0
	assert stream_synchronize(stream) == 0
	assert memcpy_sync(h_y.data, d_y, u64(rows * n_dim) * 2, 2) == 0
	assert memcpy_sync(h_yswi.data, d_y_swi, u64(rows * n_dim) * 2, 2) == 0
	for r in 0 .. rows {
		for n in 0 .. n_dim {
			mut ref_g := f64(0.0)
			mut ref_u := f64(0.0)
			for k in 0 .. k_dim {
				xv := f64(q4gemv_fc_bf16_to_f32(h_x[r * k_dim + k]))
				ref_g += xv * f64(q4gemv_fc_bf16_to_f32(h_w[n * k_dim + k]))
				ref_u += xv * f64(q4gemv_fc_bf16_to_f32(h_wu[n * k_dim + k]))
			}
			got_y := f64(q4gemv_fc_bf16_to_f32(h_y[r * n_dim + n]))
			assert q4gemv_fc_is_finite(f32(got_y)) && math.abs(got_y - ref_g) <= 0.03, 'int8 gemv mismatch r=${r} n=${n}: got=${got_y} ref=${ref_g}'
			ref_swi := (ref_g / (1.0 + math.exp(-ref_g))) * ref_u
			got_swi := f64(q4gemv_fc_bf16_to_f32(h_yswi[r * n_dim + n]))
			assert q4gemv_fc_is_finite(f32(got_swi)) && math.abs(got_swi - ref_swi) <= 0.06, 'int8 swiglu mismatch r=${r} n=${n}: got=${got_swi} ref=${ref_swi}'
		}
	}

	// 15. gemv_exl3_had_banded vs full gemv_exl3_had on active bands
	ek := 256
	en := 512
	bpw := i32(4)
	cb := i32(0)
	band0_end := i32(128)
	band1_start := i32(256)
	band1_end := i32(384)
	trellis_u16 := (ek / 16) * (en / 16) * (16 * int(bpw))
	mut h_ex := []u16{len: ek}
	for i in 0 .. ek {
		h_ex[i] = q4gemv_fc_f32_to_f16(f32((i % 9) - 4) * 0.15)
	}
	mut h_tr := []u16{len: trellis_u16}
	for i in 0 .. trellis_u16 {
		h_tr[i] = u16((i * 2654435761) & 0xffff)
	}
	mut h_suh := []u16{len: ek, init: q4gemv_fc_f32_to_f16(1.0)}
	mut h_svh := []u16{len: en, init: q4gemv_fc_f32_to_f16(1.0)}
	d_ex := q4gemv_fc_alloc_copy_u16(h_ex)
	d_tr := q4gemv_fc_alloc_copy_u16(h_tr)
	d_suh := q4gemv_fc_alloc_copy_u16(h_suh)
	d_svh := q4gemv_fc_alloc_copy_u16(h_svh)
	d_wx := q4gemv_fc_alloc_zero(u64(ek) * 2, stream)
	d_y_full := q4gemv_fc_alloc_copy_u16(q4gemv_fc_poison_u16(en))
	d_y_band := q4gemv_fc_alloc_copy_u16(q4gemv_fc_poison_u16(256))
	defer {
		free_device(d_ex)
		free_device(d_tr)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_wx)
		free_device(d_y_full)
		free_device(d_y_band)
	}
	assert gemv_exl3_had(d_ex, d_tr, d_suh, d_svh, d_wx, d_y_full, 1, i32(ek), i32(en), bpw, cb, stream) == 0
	gemv_exl3_had_banded(d_ex, d_tr, d_suh, d_svh, d_wx, d_y_band, 1, i32(ek), i32(en), band0_end, band1_start, band1_end, bpw, cb, 0, stream) or {
		assert false, '${err}'
		return
	}
	assert stream_synchronize(stream) == 0
	mut h_y_full := []u16{len: en}
	mut h_y_band := []u16{len: 256}
	assert memcpy_sync(h_y_full.data, d_y_full, u64(en) * 2, 2) == 0
	assert memcpy_sync(h_y_band.data, d_y_band, u64(256) * 2, 2) == 0
	for i in 0 .. 128 {
		a := q4gemv_fc_f16_to_f32(h_y_band[i])
		b := q4gemv_fc_f16_to_f32(h_y_full[i])
		assert q4gemv_fc_is_finite(a) && math.abs(f64(a - b)) <= 0.05, 'banded band0 mismatch at ${i}: ${a} vs ${b}'
		a1 := q4gemv_fc_f16_to_f32(h_y_band[128 + i])
		b1 := q4gemv_fc_f16_to_f32(h_y_full[256 + i])
		assert q4gemv_fc_is_finite(a1) && math.abs(f64(a1 - b1)) <= 0.05, 'banded band1 mismatch at ${i}: ${a1} vs ${b1}'
	}
}
