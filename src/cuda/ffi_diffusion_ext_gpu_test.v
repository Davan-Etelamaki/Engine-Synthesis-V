// Scope: GPU FFI verification for extended diffusion CUDA kernel wrappers.
// Targets: fill/broadcast, FP8/BF16 casts, tanh, transpose, patchify/unpatchify, softmax,
//          sinusoidal_ex, gated_res_adaln, sampler/ODE/SDE steps, FA3, SageAttn2, SVDQuant, FP8 linear.
// Invariants: exact elementwise formulas, bit-exact patchify round-trip, Philox seed reproducibility, finite outputs.
// Roofline: small functional test shapes exercising launch ABI, memory safety, and cleanup.
module cuda

import math

fn diff_ext_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn diff_ext_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn diff_ext_alloc(bytes u64) voidptr {
	return malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
}

fn diff_ext_finite_bf16(buf []u16) {
	for i, b in buf {
		v := diff_ext_bf16_to_f32(b)
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), 'non-finite BF16 at idx=${i}: 0x${b:04x}'
	}
}

fn diff_ext_finite_f32(buf []f32) {
	for i, v in buf {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), 'non-finite f32 at idx=${i}: ${v}'
	}
}

fn test_diff_ext_elementwise_and_layout_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		defer { stream_destroy(stream) }

		// 1. diff_fill_u16 and diff_broadcast_f32
		d_u16 := diff_ext_alloc(16 * 2)
		d_f32 := diff_ext_alloc(16 * 4)
		defer {
			free_device(d_u16)
			free_device(d_f32)
		}
		assert unsafe { diff_fill_u16(&u16(d_u16), u16(0x3f80), 16, stream) } == 0
		assert unsafe { diff_broadcast_f32(&f32(d_f32), f32(3.25), 16, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_u16 := []u16{len: 16}
		mut h_f32 := []f32{len: 16}
		assert memcpy_sync(h_u16.data, d_u16, 32, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_f32.data, d_f32, 64, cuda_memcpy_device_to_host) == 0
		for i in 0 .. 16 {
			assert h_u16[i] == u16(0x3f80)
			assert h_f32[i] == f32(3.25)
		}

		// 2. diff_fp8_e4m3_to_bf16 (0x00=0.0, 0x38=1.0, 0x7f=NaN)
		h_fp8 := [u8(0x00), u8(0x38), u8(0x7f)]
		d_fp8 := diff_ext_alloc(3)
		d_bf := diff_ext_alloc(3 * 2)
		defer {
			free_device(d_fp8)
			free_device(d_bf)
		}
		assert memcpy_sync(d_fp8, h_fp8.data, 3, cuda_memcpy_host_to_device) == 0
		assert unsafe { diff_fp8_e4m3_to_bf16(&u8(d_fp8), d_bf, 3, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_bf := []u16{len: 3}
		assert memcpy_sync(h_bf.data, d_bf, 6, cuda_memcpy_device_to_host) == 0
		assert diff_ext_bf16_to_f32(h_bf[0]) == 0.0
		assert math.abs(f64(diff_ext_bf16_to_f32(h_bf[1]) - 1.0)) < 0.01
		assert math.is_nan(f64(diff_ext_bf16_to_f32(h_bf[2])))

		// 3. diff_tanh_bf16
		h_tin := [diff_ext_f32_to_bf16(-1.0), diff_ext_f32_to_bf16(0.0), diff_ext_f32_to_bf16(1.0)]
		assert memcpy_sync(d_bf, h_tin.data, 6, cuda_memcpy_host_to_device) == 0
		assert diff_tanh_bf16(d_bf, d_bf, 3, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_bf.data, d_bf, 6, cuda_memcpy_device_to_host) == 0
		assert math.abs(f64(diff_ext_bf16_to_f32(h_bf[0]) - f32(math.tanh(-1.0)))) < 0.02
		assert math.abs(f64(diff_ext_bf16_to_f32(h_bf[1]))) < 0.01
		assert math.abs(f64(diff_ext_bf16_to_f32(h_bf[2]) - f32(math.tanh(1.0)))) < 0.02

		// 4. diff_transpose_2d_bf16 [2, 3] -> [3, 2]
		h_mat := [diff_ext_f32_to_bf16(1), diff_ext_f32_to_bf16(2), diff_ext_f32_to_bf16(3),
			diff_ext_f32_to_bf16(4), diff_ext_f32_to_bf16(5), diff_ext_f32_to_bf16(6)]
		d_m0 := diff_ext_alloc(6 * 2)
		d_m1 := diff_ext_alloc(6 * 2)
		defer {
			free_device(d_m0)
			free_device(d_m1)
		}
		assert memcpy_sync(d_m0, h_mat.data, 12, cuda_memcpy_host_to_device) == 0
		assert diff_transpose_2d_bf16(d_m0, d_m1, 2, 3, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_mt := []u16{len: 6}
		assert memcpy_sync(h_mt.data, d_m1, 12, cuda_memcpy_device_to_host) == 0
		assert h_mt[0] == h_mat[0] && h_mt[1] == h_mat[3] && h_mt[2] == h_mat[1]
		assert h_mt[3] == h_mat[4] && h_mt[4] == h_mat[2] && h_mt[5] == h_mat[5]

		// 5. diff_patchify_bf16 & diff_unpatchify_bf16 bit-exact round-trip [1, 2, 4, 4] p=2
		pn := 1 * 2 * 4 * 4
		mut h_img := []u16{len: pn}
		for i in 0 .. pn {
			h_img[i] = diff_ext_f32_to_bf16(f32(i + 1) * 0.5)
		}
		d_p0 := diff_ext_alloc(u64(pn * 2))
		d_pt := diff_ext_alloc(u64(pn * 2))
		d_p1 := diff_ext_alloc(u64(pn * 2))
		defer {
			free_device(d_p0)
			free_device(d_pt)
			free_device(d_p1)
		}
		assert memcpy_sync(d_p0, h_img.data, u64(pn * 2), cuda_memcpy_host_to_device) == 0
		assert diff_patchify_bf16(d_p0, d_pt, 1, 2, 4, 4, 2, stream) == 0
		assert diff_unpatchify_bf16(d_pt, d_p1, 1, 2, 4, 4, 2, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_rt := []u16{len: pn}
		assert memcpy_sync(h_rt.data, d_p1, u64(pn * 2), cuda_memcpy_device_to_host) == 0
		assert h_rt == h_img

		// 6. diff_softmax_rows_bf16 (uniform row -> 0.25 each, sum=1.0)
		h_sm := [diff_ext_f32_to_bf16(1.0), diff_ext_f32_to_bf16(1.0), diff_ext_f32_to_bf16(1.0),
			diff_ext_f32_to_bf16(1.0)]
		d_sm0 := diff_ext_alloc(8)
		d_sm1 := diff_ext_alloc(8)
		defer {
			free_device(d_sm0)
			free_device(d_sm1)
		}
		assert memcpy_sync(d_sm0, h_sm.data, 8, cuda_memcpy_host_to_device) == 0
		assert diff_softmax_rows_bf16(d_sm0, unsafe { nil }, d_sm1, 1, 4, 0, 1.0, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_smo := []u16{len: 4}
		assert memcpy_sync(h_smo.data, d_sm1, 8, cuda_memcpy_device_to_host) == 0
		mut sum_p := f64(0.0)
		for b in h_smo {
			v := f64(diff_ext_bf16_to_f32(b))
			assert math.abs(v - 0.25) < 0.02
			sum_p += v
		}
		assert math.abs(sum_p - 1.0) < 0.03

		// 7. diff_sinusoidal_embed_ex_bf16 (batch=2, dim=8)
		h_ts := [f32(0.0), f32(500.0)]
		d_ts := diff_ext_alloc(8)
		d_se := diff_ext_alloc(2 * 8 * 2)
		defer {
			free_device(d_ts)
			free_device(d_se)
		}
		assert memcpy_sync(d_ts, h_ts.data, 8, cuda_memcpy_host_to_device) == 0
		assert unsafe { diff_sinusoidal_embed_ex_bf16(&f32(d_ts), d_se, 2, 8, 10000.0, 0, 0, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_se := []u16{len: 16}
		assert memcpy_sync(h_se.data, d_se, 32, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_se)
		assert h_se[0..8] != h_se[8..16]

		// 8. diff_gated_res_adaln_bf16 (rows=1, dim=4)
		h_res := [diff_ext_f32_to_bf16(1.0), diff_ext_f32_to_bf16(2.0), diff_ext_f32_to_bf16(3.0),
			diff_ext_f32_to_bf16(4.0)]
		h_gx := [diff_ext_f32_to_bf16(0.5), diff_ext_f32_to_bf16(0.5), diff_ext_f32_to_bf16(0.5),
			diff_ext_f32_to_bf16(0.5)]
		h_g := [diff_ext_f32_to_bf16(2.0), diff_ext_f32_to_bf16(2.0), diff_ext_f32_to_bf16(2.0),
			diff_ext_f32_to_bf16(2.0)]
		h_zero := []u16{len: 4}
		d_res := diff_ext_alloc(8)
		d_gx := diff_ext_alloc(8)
		d_g := diff_ext_alloc(8)
		d_z := diff_ext_alloc(8)
		d_ro := diff_ext_alloc(8)
		d_no := diff_ext_alloc(8)
		defer {
			free_device(d_res)
			free_device(d_gx)
			free_device(d_g)
			free_device(d_z)
			free_device(d_ro)
			free_device(d_no)
		}
		assert memcpy_sync(d_res, h_res.data, 8, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gx, h_gx.data, 8, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_g, h_g.data, 8, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_z, h_zero.data, 8, cuda_memcpy_host_to_device) == 0
		assert diff_gated_res_adaln_bf16(d_res, d_gx, d_g, d_z, d_z, d_ro, d_no, 1, 4, 1e-5, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_ro := []u16{len: 4}
		mut h_no := []u16{len: 4}
		assert memcpy_sync(h_ro.data, d_ro, 8, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_no.data, d_no, 8, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_no)
		assert math.abs(f64(diff_ext_bf16_to_f32(h_ro[0]) - 2.0)) < 0.02
		assert math.abs(f64(diff_ext_bf16_to_f32(h_ro[3]) - 5.0)) < 0.02

		// 9. diff_qwen21_res_shortcut_bf16 (DupUp3D mode=0, AvgDown3D mode=1, and invalid-arg guards)
		sc_in_c := 2
		sc_out_c := 1
		sc_h_in := 2
		sc_w_in := 2
		sc_x_len := sc_in_c * sc_h_in * sc_w_in
		sc_up_len := sc_out_c * (sc_h_in * 2) * (sc_w_in * 2)
		mut h_sc_x := []u16{len: sc_x_len}
		for i in 0 .. sc_x_len {
			h_sc_x[i] = diff_ext_f32_to_bf16(f32(i + 1) * 0.5)
		}
		mut h_sc_up := []u16{len: sc_up_len}
		for i in 0 .. sc_up_len {
			h_sc_up[i] = diff_ext_f32_to_bf16(1.0)
		}
		h_sc_dn := [diff_ext_f32_to_bf16(0.5)]
		d_sc_x := diff_ext_alloc(u64(sc_x_len * 2))
		d_sc_up := diff_ext_alloc(u64(sc_up_len * 2))
		d_sc_dn := diff_ext_alloc(2)
		defer {
			free_device(d_sc_x)
			free_device(d_sc_up)
			free_device(d_sc_dn)
		}
		assert memcpy_sync(d_sc_x, h_sc_x.data, u64(sc_x_len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sc_up, h_sc_up.data, u64(sc_up_len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sc_dn, h_sc_dn.data, 2, cuda_memcpy_host_to_device) == 0

		// Invalid-arg guards: null ptr, aliased ptr, invalid mode
		assert diff_qwen21_res_shortcut_bf16(unsafe { nil }, d_sc_up, 1, sc_in_c, sc_out_c,
			sc_h_in, sc_w_in, 1, 2, 0, stream) != 0
		assert diff_qwen21_res_shortcut_bf16(d_sc_up, d_sc_up, 1, sc_in_c, sc_out_c, sc_h_in,
			sc_w_in, 1, 2, 0, stream) != 0
		assert diff_qwen21_res_shortcut_bf16(d_sc_x, d_sc_up, 1, sc_in_c, sc_out_c, sc_h_in,
			sc_w_in, 1, 2, 2, stream) != 0

		// DupUp3D (mode=0, ft=1, fs=2): out[0, yo, xo] += x[ic, yo/2, xo/2] with ic = (2*(yo%2)+(xo%2))/2 = yo%2
		assert diff_qwen21_res_shortcut_bf16(d_sc_x, d_sc_up, 1, sc_in_c, sc_out_c, sc_h_in,
			sc_w_in, 1, 2, 0, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_sc_up_out := []u16{len: sc_up_len}
		assert memcpy_sync(h_sc_up_out.data, d_sc_up, u64(sc_up_len * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_sc_up_out)
		for yo in 0 .. 4 {
			for xo in 0 .. 4 {
				ic := yo % 2
				yi := yo / 2
				xi := xo / 2
				expected := f32(1.0) + diff_ext_bf16_to_f32(h_sc_x[ic * 4 + yi * 2 + xi])
				got := diff_ext_bf16_to_f32(h_sc_up_out[yo * 4 + xo])
				assert math.abs(f64(got - expected)) < 0.02
			}
		}

		// AvgDown3D (mode=1, ft=2, fs=2): group_size=16, accumulates t_sub==1 (all 8 elements) / 16
		assert diff_qwen21_res_shortcut_bf16(d_sc_x, d_sc_dn, 1, sc_in_c, sc_out_c, sc_h_in,
			sc_w_in, 2, 2, 1, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_sc_dn_out := []u16{len: 1}
		assert memcpy_sync(h_sc_dn_out.data, d_sc_dn, 2, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_sc_dn_out)
		mut sc_sum := f32(0.0)
		for v in h_sc_x {
			sc_sum += diff_ext_bf16_to_f32(v)
		}
		sc_dn_expected := f32(0.5) + sc_sum / f32(16.0)
		assert math.abs(f64(diff_ext_bf16_to_f32(h_sc_dn_out[0]) - sc_dn_expected)) < 0.02
	}
}

fn test_diff_ext_samplers_and_conversion_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		defer { stream_destroy(stream) }

		n := 8
		nb := u64(n * 4)
		mut hx := []f32{len: n}
		mut ha := []f32{len: n}
		mut hb := []f32{len: n}
		mut hm := []f32{len: n}
		for i in 0 .. n {
			hx[i] = f32(i + 1) * 0.5
			ha[i] = f32(0.25) * f32(i)
			hb[i] = f32(-0.1) * f32(i + 1)
			hm[i] = if i % 2 == 0 { f32(1.0) } else { f32(0.0) }
		}
		d_x := diff_ext_alloc(nb)
		d_a := diff_ext_alloc(nb)
		d_b := diff_ext_alloc(nb)
		d_m := diff_ext_alloc(nb)
		d_o1 := diff_ext_alloc(nb)
		d_o2 := diff_ext_alloc(nb)
		defer {
			free_device(d_x)
			free_device(d_a)
			free_device(d_b)
			free_device(d_m)
			free_device(d_o1)
			free_device(d_o2)
		}
		assert memcpy_sync(d_x, hx.data, nb, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_a, ha.data, nb, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_b, hb.data, nb, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_m, hm.data, nb, cuda_memcpy_host_to_device) == 0
		mut ho1 := []f32{len: n}
		mut ho2 := []f32{len: n}

		// velocity_to_x0: x - sigma * v
		assert unsafe { diff_velocity_to_x0_f32(&f32(d_x), &f32(d_a), &f32(d_o1), i64(n), 0.4, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		for i in 0 .. n {
			assert math.abs(f64(ho1[i] - (hx[i] - 0.4 * ha[i]))) < 1e-5
		}

		// eps_v_to_x0 + ddim_x0_to_eps round-trip (kind=0: eps)
		assert unsafe { diff_eps_v_to_x0_f32(&f32(d_x), &f32(d_a), &f32(d_o1), i64(n), 0.8, 0.6, 0, stream) } == 0
		assert unsafe { diff_ddim_x0_to_eps_f32(&f32(d_x), &f32(d_o1), &f32(d_o2), i64(n), 0.8, 0.6, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho2.data, d_o2, nb, cuda_memcpy_device_to_host) == 0
		for i in 0 .. n {
			assert math.abs(f64(ho2[i] - ha[i])) < 1e-5
		}

		// inpaint_blend_spatial (1-ch hard mode): mask*x_next + (1-mask)*known
		assert unsafe { diff_inpaint_blend_spatial_f32(&f32(d_x), &f32(d_a), &f32(d_m), &f32(d_o1), 1, i32(n), 0, 0.0, 1.0, 0.0, 0.0, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		for i in 0 .. n {
			exp := if i % 2 == 0 { hx[i] } else { ha[i] }
			assert math.abs(f64(ho1[i] - exp)) < 1e-5
		}

		// edm_precond: c_skip*x + c_out*model_out
		assert unsafe { diff_edm_precond_f32(&f32(d_x), &f32(d_a), &f32(d_o1), i64(n), 0.3, 0.7, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		for i in 0 .. n {
			assert math.abs(f64(ho1[i] - (0.3 * hx[i] + 0.7 * ha[i]))) < 1e-5
		}

		// heun_step: x + 0.5*dt*(d1 + d2)
		assert unsafe { diff_heun_step_f32(&f32(d_x), &f32(d_a), &f32(d_b), &f32(d_o1), i64(n), 0.2, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		for i in 0 .. n {
			assert math.abs(f64(ho1[i] - (hx[i] + 0.1 * (ha[i] + hb[i])))) < 1e-5
		}

		// unipc_bh2_step (predictor and corrector; h = log(0.8/0.6) - log(0.9/0.4) < 0, so h_prev < 0)
		assert unsafe { diff_unipc_bh2_step_f32(&f32(d_x), &f32(d_a), &f32(d_b), &f32(d_o1), i64(n), 0.9, 0.4, 0.8, 0.6, -0.2, 0, stream) } == 0
		assert unsafe { diff_unipc_bh2_step_f32(&f32(d_x), &f32(d_a), &f32(d_b), &f32(d_o2), i64(n), 0.9, 0.4, 0.8, 0.6, -0.2, 1, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ho2.data, d_o2, nb, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(ho1)
		diff_ext_finite_f32(ho2)

		// Philox-seeded SDE/ancestral steps: reproducibility under identical seed
		assert unsafe { diff_euler_a_step_f32(&f32(d_x), &f32(d_a), &f32(d_o1), i64(n), 0.8, 0.4, 1.0, u64(42), u32(1), stream) } == 0
		assert unsafe { diff_euler_a_step_f32(&f32(d_x), &f32(d_a), &f32(d_o2), i64(n), 0.8, 0.4, 1.0, u64(42), u32(1), stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ho2.data, d_o2, nb, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(ho1)
		assert ho1 == ho2

		assert unsafe { diff_dpmpp_2m_sde_step_f32(&f32(d_x), &f32(d_a), &f32(d_b), &f32(d_o1), i64(n), 0.8, 0.4, 0.2, 1.0, u64(7), u32(2), stream) } == 0
		assert unsafe { diff_dpmpp_2m_sde_step_f32(&f32(d_x), &f32(d_a), &f32(d_b), &f32(d_o2), i64(n), 0.8, 0.4, 0.2, 1.0, u64(7), u32(2), stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ho2.data, d_o2, nb, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(ho1)
		assert ho1 == ho2

		assert unsafe { diff_ddim_step_f32(&f32(d_x), &f32(d_a), &f32(d_o1), i64(n), 0.8, 0.9, 0.5, u64(99), u32(0), stream) } == 0
		assert unsafe { diff_ddim_step_f32(&f32(d_x), &f32(d_a), &f32(d_o2), i64(n), 0.8, 0.9, 0.5, u64(99), u32(0), stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(ho1.data, d_o1, nb, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(ho2.data, d_o2, nb, cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(ho1)
		assert ho1 == ho2
	}
}

fn test_diff_ext_attention_svdquant_and_fp8_linear_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		defer { stream_destroy(stream) }

		// Attention: B=1, seq=4, heads=2, hd=64
		an := 1 * 4 * 2 * 64
		mut h_q := []u16{len: an}
		for i in 0 .. an {
			h_q[i] = diff_ext_f32_to_bf16(f32((i % 7) - 3) * 0.1)
		}
		d_q := diff_ext_alloc(u64(an * 2))
		d_o := diff_ext_alloc(u64(an * 2))
		defer {
			free_device(d_q)
			free_device(d_o)
		}
		assert memcpy_sync(d_q, h_q.data, u64(an * 2), cuda_memcpy_host_to_device) == 0
		sc := f32(1.0 / math.sqrt(64.0))
		mut h_ao := []u16{len: an}

		assert diff_fa3_bf16(d_o, d_q, d_q, d_q, 1, 4, 4, 2, 2, 64, sc, 0, 1, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_ao.data, d_o, u64(an * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_ao)

		assert diff_fa3_fp8(d_o, d_q, d_q, d_q, 1, 4, 4, 2, 2, 64, sc, 0, 0, 0, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_ao.data, d_o, u64(an * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_ao)

		assert diff_sage_attn2_bf16(d_o, d_q, d_q, d_q, 1, 4, 4, 2, 2, 64, sc, 0, 0, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_ao.data, d_o, u64(an * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_ao)

		// SVDQuant pack_w4, quant_act_w4, w4a4_bf16 (m=16, n=32, k=64, group=64, rank=4)
		m := 16
		n := 32
		k := 64
		gs := 64
		rank := 4
		d_w := diff_ext_alloc(u64(n * k * 2))
		d_wp := diff_ext_alloc(u64(n * k / 2))
		d_ws := diff_ext_alloc(u64(n * (k / gs) * 4))
		d_wz := diff_ext_alloc(u64(n * (k / gs) * 4))
		d_x := diff_ext_alloc(u64(m * k * 2))
		d_xp := diff_ext_alloc(u64(m * k / 2))
		d_xs := diff_ext_alloc(u64(m * (k / gs) * 4))
		d_xz := diff_ext_alloc(u64(m * (k / gs) * 4))
		d_l1 := diff_ext_alloc(u64(rank * k * 2))
		d_l2 := diff_ext_alloc(u64(n * rank * 2))
		d_lr := diff_ext_alloc(u64(m * rank * 4))
		d_out := diff_ext_alloc(u64(m * n * 2))
		d_w8 := diff_ext_alloc(u64(n * k))
		d_x8 := diff_ext_alloc(u64(m * k))
		defer {
			free_device(d_w)
			free_device(d_wp)
			free_device(d_ws)
			free_device(d_wz)
			free_device(d_x)
			free_device(d_xp)
			free_device(d_xs)
			free_device(d_xz)
			free_device(d_l1)
			free_device(d_l2)
			free_device(d_lr)
			free_device(d_out)
			free_device(d_w8)
			free_device(d_x8)
		}
		assert memset_async(d_w, 0x3f, u64(n * k * 2), stream) == 0
		assert memset_async(d_x, 0x3f, u64(m * k * 2), stream) == 0
		assert memset_async(d_l1, 0, u64(rank * k * 2), stream) == 0
		assert memset_async(d_l2, 0, u64(n * rank * 2), stream) == 0
		assert unsafe { diff_svdquant_pack_w4(d_w, &u8(d_wp), &f32(d_ws), &f32(d_wz), n, k, gs, stream) } == 0
		assert unsafe { diff_svdquant_quant_act_w4(d_x, &u8(d_xp), &f32(d_xs), &f32(d_xz), m, k, gs, stream) } == 0
		assert unsafe { diff_svdquant_w4a4_bf16(d_x, &u8(d_wp), &f32(d_ws), &f32(d_wz), d_l1, d_l2, nil, d_out, &u8(d_xp), &f32(d_xs), &f32(d_xz), &f32(d_lr), m, n, k, gs, rank, 0, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_mo := []u16{len: m * n}
		assert memcpy_sync(h_mo.data, d_out, u64(m * n * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_mo)

		// FP8 E4M3 linear
		assert memset_async(d_w8, 0x38, u64(n * k), stream) == 0
		assert unsafe { diff_linear_fp8_e4m3_bf16(d_x, &u8(d_w8), &f32(d_ws), nil, d_out, &u8(d_x8), &f32(d_xs), m, k, n, 0, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_mo.data, d_out, u64(m * n * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_mo)
	}
}

fn test_diff_ext_new_wrappers_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		defer { stream_destroy(stream) }

		// 1. diff_inpaint_blend_spatial_f32 (c=2, hw=4, hard + soft modes + invalid arg)
		ib_c := 2
		ib_hw := 4
		ib_n := ib_c * ib_hw
		ib_xn := [f32(1.0), 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0]
		ib_kn := [f32(10.0), 20.0, 30.0, 40.0, 5.0, 6.0, 7.0, 8.0]
		ib_m := [f32(0.0), 0.25, 0.75, 1.0]
		d_ib_xn := diff_ext_alloc(u64(ib_n * 4))
		d_ib_kn := diff_ext_alloc(u64(ib_n * 4))
		d_ib_m := diff_ext_alloc(u64(ib_hw * 4))
		d_ib_out := diff_ext_alloc(u64(ib_n * 4))
		defer {
			free_device(d_ib_xn)
			free_device(d_ib_kn)
			free_device(d_ib_m)
			free_device(d_ib_out)
		}
		assert memcpy_sync(d_ib_xn, ib_xn.data, u64(ib_n * 4), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ib_kn, ib_kn.data, u64(ib_n * 4), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ib_m, ib_m.data, u64(ib_hw * 4), cuda_memcpy_host_to_device) == 0
		assert unsafe { diff_inpaint_blend_spatial_f32(&f32(d_ib_xn), &f32(d_ib_kn), &f32(d_ib_m), &f32(d_ib_out), ib_c, ib_hw, 1, 1.5, 1.0, 0.0, 0.0, stream) } != 0
		assert unsafe { diff_inpaint_blend_spatial_f32(&f32(d_ib_xn), &f32(d_ib_kn), &f32(d_ib_m), &f32(d_ib_out), ib_c, ib_hw, 0, 0.0, 1.0, 0.0, 0.0, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_ib_out := []f32{len: ib_n}
		assert memcpy_sync(h_ib_out.data, d_ib_out, u64(ib_n * 4), cuda_memcpy_device_to_host) == 0
		for i in 0 .. ib_n {
			m := ib_m[i % ib_hw]
			exp := m * ib_xn[i] + (f32(1.0) - m) * ib_kn[i]
			assert math.abs(f64(h_ib_out[i] - exp)) < 1e-5
		}
		assert unsafe { diff_inpaint_blend_spatial_f32(&f32(d_ib_xn), &f32(d_ib_kn), &f32(d_ib_m), &f32(d_ib_out), ib_c, ib_hw, 1, 0.4, 1.25, 6.0, 0.5, stream) } == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_ib_out.data, d_ib_out, u64(ib_n * 4), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(h_ib_out)
		assert math.abs(f64(h_ib_out[0] - ib_kn[0])) < 1e-5
		assert math.abs(f64(h_ib_out[3] - ib_xn[3])) < 1e-5

		// 2. diff_lora_apply_bf16_checked (rows=2, in=4, out=3, rank=2, scale=0.5)
		lr_rows := 2
		lr_in := 4
		lr_out := 3
		lr_rank := 2
		lr_scale := f32(0.5)
		lr_x := [f32(0.5), -0.25, 1.0, 0.25, -0.5, 0.5, 0.25, 1.0]
		lr_a := [f32(1.0), 0.0, 0.5, -0.5, 0.25, 1.0, -0.25, 0.5]
		lr_b := [f32(0.5), -0.5, 1.0, 0.25, -0.25, 1.0]
		lr_base := [f32(1.0), -1.0, 0.5, 0.25, 2.0, -0.5]
		mut h_lr_x := []u16{len: lr_x.len}
		mut h_lr_a := []u16{len: lr_a.len}
		mut h_lr_b := []u16{len: lr_b.len}
		mut h_lr_o := []u16{len: lr_base.len}
		for i, v in lr_x {
			h_lr_x[i] = diff_ext_f32_to_bf16(v)
		}
		for i, v in lr_a {
			h_lr_a[i] = diff_ext_f32_to_bf16(v)
		}
		for i, v in lr_b {
			h_lr_b[i] = diff_ext_f32_to_bf16(v)
		}
		for i, v in lr_base {
			h_lr_o[i] = diff_ext_f32_to_bf16(v)
		}
		lr_tmp_bytes := u64(lr_rows * lr_rank * 4)
		d_lr_x := diff_ext_alloc(u64(h_lr_x.len * 2))
		d_lr_a := diff_ext_alloc(u64(h_lr_a.len * 2))
		d_lr_b := diff_ext_alloc(u64(h_lr_b.len * 2))
		d_lr_o := diff_ext_alloc(u64(h_lr_o.len * 2))
		d_lr_tmp := diff_ext_alloc(lr_tmp_bytes)
		defer {
			free_device(d_lr_x)
			free_device(d_lr_a)
			free_device(d_lr_b)
			free_device(d_lr_o)
			free_device(d_lr_tmp)
		}
		assert memcpy_sync(d_lr_x, h_lr_x.data, u64(h_lr_x.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_lr_a, h_lr_a.data, u64(h_lr_a.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_lr_b, h_lr_b.data, u64(h_lr_b.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_lr_o, h_lr_o.data, u64(h_lr_o.len * 2), cuda_memcpy_host_to_device) == 0
		assert diff_lora_apply_bf16_checked(d_lr_x, d_lr_o, d_lr_a, d_lr_b, d_lr_tmp, lr_tmp_bytes - 1, lr_rows, lr_in, lr_out, lr_rank, lr_scale, stream) != 0
		assert diff_lora_apply_bf16_checked(d_lr_x, d_lr_o, d_lr_a, d_lr_b, d_lr_tmp, lr_tmp_bytes, lr_rows, lr_in, lr_out, lr_rank, lr_scale, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_lr_got := []u16{len: h_lr_o.len}
		assert memcpy_sync(h_lr_got.data, d_lr_o, u64(h_lr_got.len * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_lr_got)
		for r in 0 .. lr_rows {
			mut mid := []f64{len: lr_rank}
			for k in 0 .. lr_rank {
				mut acc := f64(0.0)
				for j in 0 .. lr_in {
					acc += f64(diff_ext_bf16_to_f32(h_lr_x[r * lr_in + j])) * f64(diff_ext_bf16_to_f32(h_lr_a[k * lr_in + j]))
				}
				mid[k] = acc
			}
			for o in 0 .. lr_out {
				mut acc := f64(0.0)
				for k in 0 .. lr_rank {
					acc += mid[k] * f64(diff_ext_bf16_to_f32(h_lr_b[o * lr_rank + k]))
				}
				exp := f64(diff_ext_bf16_to_f32(h_lr_o[r * lr_out + o])) + f64(lr_scale) * acc
				got := f64(diff_ext_bf16_to_f32(h_lr_got[r * lr_out + o]))
				assert math.abs(got - exp) < 0.05
			}
		}

		// 3. diff_rel_l1_delta_f32 (single-CTA path + invalid n guard)
		rl_curr := [f32(1.0), 2.5, -3.0, 4.0, 0.5, -1.5, 2.0, -0.5]
		rl_prev := [f32(1.0), 2.0, -2.0, 5.0, 1.0, -1.0, 2.0, 0.5]
		rl_eps := f64(1e-6)
		d_rl_c := diff_ext_alloc(u64(rl_curr.len * 4))
		d_rl_p := diff_ext_alloc(u64(rl_prev.len * 4))
		d_rl_o := diff_ext_alloc(4)
		defer {
			free_device(d_rl_c)
			free_device(d_rl_p)
			free_device(d_rl_o)
		}
		assert memcpy_sync(d_rl_c, rl_curr.data, u64(rl_curr.len * 4), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_rl_p, rl_prev.data, u64(rl_prev.len * 4), cuda_memcpy_host_to_device) == 0
		assert unsafe { diff_rel_l1_delta_f32(&f32(d_rl_c), &f32(d_rl_p), 0, rl_eps, &f32(d_rl_o), nil, stream) } != 0
		assert unsafe { diff_rel_l1_delta_f32(&f32(d_rl_c), &f32(d_rl_p), i64(rl_curr.len), rl_eps, &f32(d_rl_o), nil, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_rl_o := []f32{len: 1}
		assert memcpy_sync(h_rl_o.data, d_rl_o, 4, cuda_memcpy_device_to_host) == 0
		mut rl_num := f64(0.0)
		mut rl_den := f64(0.0)
		for i in 0 .. rl_curr.len {
			rl_num += math.abs(f64(rl_curr[i]) - f64(rl_prev[i]))
			rl_den += math.abs(f64(rl_prev[i]))
		}
		assert math.abs(f64(h_rl_o[0]) - rl_num / (rl_den + rl_eps)) < 1e-5

		// 4. diff_resize_nchw_bilinear_f32 (2x2x2 -> 2x3x3 align-corners + alias guard)
		rs_src := [f32(0.0), 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]
		d_rs_s := diff_ext_alloc(u64(rs_src.len * 4))
		d_rs_d := diff_ext_alloc(u64(2 * 3 * 3 * 4))
		defer {
			free_device(d_rs_s)
			free_device(d_rs_d)
		}
		assert memcpy_sync(d_rs_s, rs_src.data, u64(rs_src.len * 4), cuda_memcpy_host_to_device) == 0
		assert unsafe { diff_resize_nchw_bilinear_f32(&f32(d_rs_s), &f32(d_rs_s), 2, 2, 2, 3, 3, stream) } != 0
		assert unsafe { diff_resize_nchw_bilinear_f32(&f32(d_rs_s), &f32(d_rs_d), 2, 2, 2, 3, 3, stream) } == 0
		assert stream_synchronize(stream) == 0
		mut h_rs_d := []f32{len: 2 * 3 * 3}
		assert memcpy_sync(h_rs_d.data, d_rs_d, u64(h_rs_d.len * 4), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(h_rs_d)
		rs_exp_c0 := [f32(0.0), 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0]
		for i in 0 .. 9 {
			assert math.abs(f64(h_rs_d[i] - rs_exp_c0[i])) < 1e-5
			assert math.abs(f64(h_rs_d[9 + i] - (rs_exp_c0[i] + 1.0))) < 1e-5
		}

		// 5. diff_spectral_balance_bf16 (b_ch=2, s_ch=2, h=3, w=3, negative-gain guard)
		sb_ch := 2
		sb_h := 3
		sb_w := 3
		sb_n := sb_ch * sb_h * sb_w
		sb_bg := f32(1.25)
		sb_sg := f32(0.5)
		mut h_sb_b := []u16{len: sb_n}
		mut h_sb_s := []u16{len: sb_n}
		for i in 0 .. sb_n {
			h_sb_b[i] = diff_ext_f32_to_bf16(f32(i + 1) * 0.25)
			h_sb_s[i] = diff_ext_f32_to_bf16(f32((i % 5) - 2) * 0.5)
		}
		d_sb_b := diff_ext_alloc(u64(sb_n * 2))
		d_sb_s := diff_ext_alloc(u64(sb_n * 2))
		d_sb_so := diff_ext_alloc(u64(sb_n * 2))
		defer {
			free_device(d_sb_b)
			free_device(d_sb_s)
			free_device(d_sb_so)
		}
		assert memcpy_sync(d_sb_b, h_sb_b.data, u64(sb_n * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sb_s, h_sb_s.data, u64(sb_n * 2), cuda_memcpy_host_to_device) == 0
		assert diff_spectral_balance_bf16(d_sb_b, d_sb_b, sb_ch, nil, nil, 0, sb_h, sb_w, -1.0, sb_sg, stream) != 0
		assert diff_spectral_balance_bf16(d_sb_b, d_sb_b, sb_ch, d_sb_s, d_sb_so, sb_ch, sb_h, sb_w, sb_bg, sb_sg, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_sb_bo := []u16{len: sb_n}
		mut h_sb_so := []u16{len: sb_n}
		assert memcpy_sync(h_sb_bo.data, d_sb_b, u64(sb_n * 2), cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_sb_so.data, d_sb_so, u64(sb_n * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_sb_bo)
		diff_ext_finite_bf16(h_sb_so)
		for i in 0 .. sb_n {
			orig := f64(diff_ext_bf16_to_f32(h_sb_b[i]))
			exp := if i < sb_h * sb_w { orig * f64(sb_bg) } else { orig }
			assert math.abs(f64(diff_ext_bf16_to_f32(h_sb_bo[i])) - exp) < 0.05
		}
		wy := [f64(0.25), 0.5, 0.25]
		for ch in 0 .. sb_ch {
			for y in 0 .. sb_h {
				for x in 0 .. sb_w {
					mut low := f64(0.0)
					for dy in -1 .. 2 {
						cy := if y + dy < 0 { 0 } else if y + dy >= sb_h { sb_h - 1 } else { y + dy }
						xl := if x - 1 < 0 { 0 } else { x - 1 }
						xr := if x + 1 >= sb_w { sb_w - 1 } else { x + 1 }
						row := 0.25 * f64(diff_ext_bf16_to_f32(h_sb_s[(ch * sb_h + cy) * sb_w + xl])) +
							0.5 * f64(diff_ext_bf16_to_f32(h_sb_s[(ch * sb_h + cy) * sb_w + x])) +
							0.25 * f64(diff_ext_bf16_to_f32(h_sb_s[(ch * sb_h + cy) * sb_w + xr]))
						low += wy[dy + 1] * row
					}
					orig := f64(diff_ext_bf16_to_f32(h_sb_s[(ch * sb_h + y) * sb_w + x]))
					exp := f64(sb_sg) * low + (orig - low)
					got := f64(diff_ext_bf16_to_f32(h_sb_so[(ch * sb_h + y) * sb_w + x]))
					assert math.abs(got - exp) < 0.05
				}
			}
		}

		// 6. diff_swiglu_strided_bf16 (SiLU + GeGLU-tanh + alias guard)
		sw_rows := 2
		sw_stride := 8
		sw_inter := 4
		mut h_sw_in := []u16{len: sw_rows * sw_stride}
		for i in 0 .. h_sw_in.len {
			h_sw_in[i] = diff_ext_f32_to_bf16(f32((i % 7) - 3) * 0.5)
		}
		d_sw_in := diff_ext_alloc(u64(h_sw_in.len * 2))
		d_sw_out := diff_ext_alloc(u64(sw_rows * sw_inter * 2))
		defer {
			free_device(d_sw_in)
			free_device(d_sw_out)
		}
		assert memcpy_sync(d_sw_in, h_sw_in.data, u64(h_sw_in.len * 2), cuda_memcpy_host_to_device) == 0
		assert diff_swiglu_strided_bf16(d_sw_in, sw_stride, 0, 4, d_sw_in, sw_rows, sw_inter, 0, stream) != 0
		mut h_sw_out := []u16{len: sw_rows * sw_inter}
		for use_gelu in [0, 1] {
			assert diff_swiglu_strided_bf16(d_sw_in, sw_stride, 0, 4, d_sw_out, sw_rows, sw_inter, use_gelu, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(h_sw_out.data, d_sw_out, u64(h_sw_out.len * 2), cuda_memcpy_device_to_host) == 0
			diff_ext_finite_bf16(h_sw_out)
			for r in 0 .. sw_rows {
				for d in 0 .. sw_inter {
					g := f64(diff_ext_bf16_to_f32(h_sw_in[r * sw_stride + d]))
					u := f64(diff_ext_bf16_to_f32(h_sw_in[r * sw_stride + 4 + d]))
					act := if use_gelu != 0 {
						0.5 * g * (1.0 + math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
					} else {
						g / (1.0 + math.exp(-g))
					}
					got := f64(diff_ext_bf16_to_f32(h_sw_out[r * sw_inter + d]))
					assert math.abs(got - act * u) < 0.05
				}
			}
		}

		// 7. diff_scatter_kv_pair_bf16 (aligned vec8 + tail + alias guard)
		kv_elems := i64(21)
		kv_pref := i64(8)
		kv_batch_off := i64(48)
		kv_dst_len := int(kv_batch_off + kv_pref + kv_elems + 8)
		mut h_kci := []u16{len: int(kv_elems)}
		mut h_vci := []u16{len: int(kv_elems)}
		mut h_kui := []u16{len: int(kv_elems)}
		mut h_vui := []u16{len: int(kv_elems)}
		for i in 0 .. int(kv_elems) {
			h_kci[i] = diff_ext_f32_to_bf16(f32(i + 1) * 0.25)
			h_vci[i] = diff_ext_f32_to_bf16(f32(i + 2) * -0.25)
			h_kui[i] = diff_ext_f32_to_bf16(f32(i + 3) * 0.5)
			h_vui[i] = diff_ext_f32_to_bf16(f32(i + 4) * -0.5)
		}
		d_kd := diff_ext_alloc(u64(kv_dst_len * 2))
		d_vd := diff_ext_alloc(u64(kv_dst_len * 2))
		d_kci := diff_ext_alloc(u64(kv_elems * 2))
		d_vci := diff_ext_alloc(u64(kv_elems * 2))
		d_kui := diff_ext_alloc(u64(kv_elems * 2))
		d_vui := diff_ext_alloc(u64(kv_elems * 2))
		defer {
			free_device(d_kd)
			free_device(d_vd)
			free_device(d_kci)
			free_device(d_vci)
			free_device(d_kui)
			free_device(d_vui)
		}
		assert memcpy_sync(d_kci, h_kci.data, u64(kv_elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_vci, h_vci.data, u64(kv_elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_kui, h_kui.data, u64(kv_elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_vui, h_vui.data, u64(kv_elems * 2), cuda_memcpy_host_to_device) == 0
		assert diff_scatter_kv_pair_bf16(d_kd, d_vd, d_kci, d_vci, d_kui, d_vui, kv_pref, kv_pref + 1, kv_elems, stream) != 0
		assert diff_scatter_kv_pair_bf16(d_kd, d_vd, d_kci, d_vci, d_kui, d_vui, kv_pref, kv_batch_off + kv_pref, kv_elems, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_kd := []u16{len: kv_dst_len}
		mut h_vd := []u16{len: kv_dst_len}
		assert memcpy_sync(h_kd.data, d_kd, u64(kv_dst_len * 2), cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_vd.data, d_vd, u64(kv_dst_len * 2), cuda_memcpy_device_to_host) == 0
		for i in 0 .. int(kv_elems) {
			assert h_kd[int(kv_pref) + i] == h_kci[i]
			assert h_vd[int(kv_pref) + i] == h_vci[i]
			assert h_kd[int(kv_batch_off + kv_pref) + i] == h_kui[i]
			assert h_vd[int(kv_batch_off + kv_pref) + i] == h_vui[i]
		}

		// 8. diff_pack_control_129_bf16 (masked + init + z_ch guard)
		pc_hw := 33
		mut h_pc_ctrl := []u16{len: 64 * pc_hw}
		mut h_pc_init := []u16{len: 64 * pc_hw}
		mut h_pc_mask := []f32{len: pc_hw}
		for i in 0 .. 64 * pc_hw {
			h_pc_ctrl[i] = diff_ext_f32_to_bf16(f32((i % 9) - 4) * 0.25)
			h_pc_init[i] = diff_ext_f32_to_bf16(f32((i % 7) - 3) * 0.5)
		}
		for t in 0 .. pc_hw {
			h_pc_mask[t] = f32(t % 5) * 0.25
		}
		d_pc_ctrl := diff_ext_alloc(u64(64 * pc_hw * 2))
		d_pc_init := diff_ext_alloc(u64(64 * pc_hw * 2))
		d_pc_mask := diff_ext_alloc(u64(pc_hw * 4))
		d_pc_out := diff_ext_alloc(u64(pc_hw * 129 * 2))
		defer {
			free_device(d_pc_ctrl)
			free_device(d_pc_init)
			free_device(d_pc_mask)
			free_device(d_pc_out)
		}
		assert memcpy_sync(d_pc_ctrl, h_pc_ctrl.data, u64(64 * pc_hw * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_pc_init, h_pc_init.data, u64(64 * pc_hw * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_pc_mask, h_pc_mask.data, u64(pc_hw * 4), cuda_memcpy_host_to_device) == 0
		assert diff_pack_control_129_bf16(d_pc_ctrl, unsafe { &f32(d_pc_mask) }, d_pc_init, d_pc_out, 32, pc_hw, stream) != 0
		assert diff_pack_control_129_bf16(d_pc_ctrl, unsafe { &f32(d_pc_mask) }, d_pc_init, d_pc_out, 64, pc_hw, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_pc_out := []u16{len: pc_hw * 129}
		assert memcpy_sync(h_pc_out.data, d_pc_out, u64(pc_hw * 129 * 2), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_bf16(h_pc_out)
		for t in 0 .. pc_hw {
			keep := 1.0 - f64(h_pc_mask[t])
			assert h_pc_out[t * 129] == h_pc_ctrl[t]
			assert math.abs(f64(diff_ext_bf16_to_f32(h_pc_out[t * 129 + 64])) - keep) < 0.02
			exp_i := f64(diff_ext_bf16_to_f32(h_pc_init[t])) * keep
			assert math.abs(f64(diff_ext_bf16_to_f32(h_pc_out[t * 129 + 65])) - exp_i) < 0.05
		}

		// 9. diff_taylorseer_record_f32 & diff_taylorseer_forecast_f32 (exact quadratic)
		ts_n := 8
		ts_gap := 2
		d_ts_ring := diff_ext_alloc(u64(3 * ts_n * 4))
		d_ts_curr := diff_ext_alloc(u64(ts_n * 4))
		d_ts_out := diff_ext_alloc(u64(ts_n * 4))
		defer {
			free_device(d_ts_ring)
			free_device(d_ts_curr)
			free_device(d_ts_out)
		}
		h_ts_zero := []f32{len: 3 * ts_n}
		assert memcpy_sync(d_ts_ring, h_ts_zero.data, u64(3 * ts_n * 4), cuda_memcpy_host_to_device) == 0
		for kf in 0 .. 3 {
			t := f32(kf * ts_gap)
			mut hc := []f32{len: ts_n}
			for i in 0 .. ts_n {
				hc[i] = f32(i + 1) + 0.5 * t + 0.25 * t * t
			}
			assert memcpy_sync(d_ts_curr, hc.data, u64(ts_n * 4), cuda_memcpy_host_to_device) == 0
			assert diff_taylorseer_record_f32(unsafe { &f32(d_ts_curr) }, unsafe { &f32(d_ts_ring) }, kf, ts_gap, ts_n, stream) == 0
			assert stream_synchronize(stream) == 0
		}
		assert diff_taylorseer_forecast_f32(unsafe { &f32(d_ts_ring) }, unsafe { &f32(d_ts_out) }, 2, 1, ts_n, stream) == 0
		assert stream_synchronize(stream) == 0
		mut h_ts_out := []f32{len: ts_n}
		assert memcpy_sync(h_ts_out.data, d_ts_out, u64(ts_n * 4), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(h_ts_out)
		t_pred := f64(5.0)
		for i in 0 .. ts_n {
			exp := f64(i + 1) + 0.5 * t_pred + 0.25 * t_pred * t_pred
			assert math.abs(f64(h_ts_out[i]) - exp) < 1e-4
		}

		// 10. diff_pag_combine_f32 (CFG+PAG + single-branch PAG) & diff_cfg_zero_star_f32
		g_n := 16
		mut h_gc := []f32{len: g_n}
		mut h_gu := []f32{len: g_n}
		mut h_gp := []f32{len: g_n}
		for i in 0 .. g_n {
			h_gc[i] = f32(i + 1) * 0.25
			h_gu[i] = f32((i % 5) - 2) * 0.5
			h_gp[i] = f32(i) * -0.125
		}
		d_gc := diff_ext_alloc(u64(g_n * 4))
		d_gu := diff_ext_alloc(u64(g_n * 4))
		d_gp := diff_ext_alloc(u64(g_n * 4))
		d_go := diff_ext_alloc(u64(g_n * 4))
		defer {
			free_device(d_gc)
			free_device(d_gu)
			free_device(d_gp)
			free_device(d_go)
		}
		assert memcpy_sync(d_gc, h_gc.data, u64(g_n * 4), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gu, h_gu.data, u64(g_n * 4), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gp, h_gp.data, u64(g_n * 4), cuda_memcpy_host_to_device) == 0
		mut h_go := []f32{len: g_n}
		assert diff_pag_combine_f32(unsafe { &f32(d_gc) }, unsafe { &f32(d_gu) }, unsafe { &f32(d_gp) }, unsafe { &f32(d_go) }, 4.0, 1.5, g_n, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_go.data, d_go, u64(g_n * 4), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(h_go)
		for i in 0 .. g_n {
			exp := f64(h_gc[i]) + 3.0 * (f64(h_gc[i]) - f64(h_gu[i])) + 1.5 * (f64(h_gc[i]) - f64(h_gp[i]))
			assert math.abs(f64(h_go[i]) - exp) < 1e-5
		}
		assert diff_pag_combine_f32(unsafe { &f32(d_gc) }, unsafe { &f32(nil) }, unsafe { &f32(d_gp) }, unsafe { &f32(d_go) }, 4.0, 2.0, g_n, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_go.data, d_go, u64(g_n * 4), cuda_memcpy_device_to_host) == 0
		for i in 0 .. g_n {
			exp := f64(h_gc[i]) + 2.0 * (f64(h_gc[i]) - f64(h_gp[i]))
			assert math.abs(f64(h_go[i]) - exp) < 1e-5
		}

		assert diff_cfg_zero_star_f32(unsafe { &f32(d_gc) }, unsafe { &f32(d_gu) }, unsafe { &f32(d_go) }, 3.5, unsafe { &f64(nil) }, g_n, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_go.data, d_go, u64(g_n * 4), cuda_memcpy_device_to_host) == 0
		diff_ext_finite_f32(h_go)
		mut dot := f64(0.0)
		mut nsq := f64(0.0)
		for i in 0 .. g_n {
			dot += f64(h_gc[i]) * f64(h_gu[i])
			nsq += f64(h_gu[i]) * f64(h_gu[i])
		}
		s_star := dot / (nsq + 1e-8)
		for i in 0 .. g_n {
			su := s_star * f64(h_gu[i])
			exp := su + 3.5 * (f64(h_gc[i]) - su)
			assert math.abs(f64(h_go[i]) - exp) < 1e-5
		}
	}
}
