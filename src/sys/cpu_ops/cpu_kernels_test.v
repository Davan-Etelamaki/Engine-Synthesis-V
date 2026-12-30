// Scope: Analytical oracle tests for src/sys/cpu_ops pure-V wrapper entry points.
// Oracle: IEEE-754 math.sqrt, exact BF16-decoded FP32 dot product, and direct matmul/conv2d.
// Coverage: cpu_fast_invsqrt_f32, cpu_bf16_gemv, cpu_bf16_argmax, preproc_linear_f32, preproc_conv2d_nchw_f32.
module cpu_ops

import math

fn f32_to_bf16_u16(v f32) u16 {
	return u16(math.f32_bits(v) >> 16)
}

fn bf16_u16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn test_cpu_fast_invsqrt_f32_matches_oracle() {
	assert cpu_fast_invsqrt_f32(0.0) == 0.0
	assert cpu_fast_invsqrt_f32(-0.0) == 0.0
	assert cpu_fast_invsqrt_f32(-4.0) == 0.0
	assert cpu_fast_invsqrt_f32(f32(math.inf(-1))) == 0.0
	assert cpu_fast_invsqrt_f32(f32(math.inf(1))) == 0.0
	assert math.is_nan(f64(cpu_fast_invsqrt_f32(f32(math.nan()))))
	samples := [math.f32_from_bits(1), f32(1e-44), 1e-40, f32(1.17549435e-38) / f32(2.0),
		1.17549435e-38, f32(2.3509887e-38), 0.25, 0.5, 1.0, 2.0, 4.0, 9.0, 16.0, 100.0, 1024.0,
		1e38, f32(3.40282347e38)]
	for x in samples {
		got := f64(cpu_fast_invsqrt_f32(x))
		want := 1.0 / math.sqrt(f64(x))
		assert !math.is_nan(got) && !math.is_inf(got, 0), 'non-finite x=${x} got=${got}'
		rel_err := math.abs(got - want) / want
		assert rel_err < 1e-6, 'x=${x} got=${got} want=${want} rel_err=${rel_err}'
	}
}

fn test_cpu_bf16_gemv_and_argmax_match_oracle() {
	out_d := 4
	in_d := 8
	mut w := []u16{len: out_d * in_d}
	x := [f32(1.0), -2.0, 0.5, 3.0, -1.5, 2.0, 0.25, -0.5]
	mut want := []f32{len: out_d}
	mut want_arg := 0
	mut want_max := f32(-1e30)
	for r := 0; r < out_d; r++ {
		mut acc := f32(0.0)
		for c := 0; c < in_d; c++ {
			raw := f32((r + 1) * (c - 3)) * f32(0.25)
			bf := f32_to_bf16_u16(raw)
			w[r * in_d + c] = bf
			acc += bf16_u16_to_f32(bf) * x[c]
		}
		want[r] = acc
		if acc > want_max {
			want_max = acc
			want_arg = r
		}
	}
	mut got := []f32{len: out_d}
	cpu_bf16_gemv(w.data, x.data, got.data, i32(out_d), i32(in_d))
	for r := 0; r < out_d; r++ {
		assert math.abs(f64(got[r] - want[r])) < 1e-5, 'row=${r} got=${got[r]} want=${want[r]}'
	}
	assert cpu_bf16_argmax(w.data, x.data, i32(out_d), i32(in_d)) == i32(want_arg)
}

fn test_preproc_linear_and_conv2d_match_oracle() {
	x := [f32(1.0), 2.0, -1.0, 0.5, 3.0, -2.0]
	w := [f32(0.5), -1.0, 2.0, 1.5, 0.25, -0.5]
	bias := [f32(0.25), -0.75]
	mut out := []f32{len: 4}
	rc := preproc_linear_f32(x.data, 2, 3, w.data, bias.data, 2, out.data)
	assert rc == 0
	for r := 0; r < 2; r++ {
		for o := 0; o < 2; o++ {
			mut acc := bias[o]
			for k := 0; k < 3; k++ {
				acc += x[r * 3 + k] * w[o * 3 + k]
			}
			assert math.abs(f64(out[r * 2 + o] - acc)) < 1e-5
		}
	}

	cx := [f32(1.0), 2.0, 3.0, 4.0]
	cw := [f32(2.0), -1.0, 0.5, 3.0]
	cb := [f32(1.0)]
	mut cout := []f32{len: 1}
	crc := preproc_conv2d_nchw_f32(cx.data, 1, 2, 2, cw.data, cb.data, 1, 2, 2, 1, 0, 1,
		cout.data)
	assert crc == 0
	want_conv := f32(1.0 * 2.0 + 2.0 * -1.0 + 3.0 * 0.5 + 4.0 * 3.0 + 1.0)
	assert math.abs(f64(cout[0] - want_conv)) < 1e-5
}

@[noinline]
fn eval_subnormal_mul_bits(a &f32, b &f32) u32 {
	mut out := [f32(0.0)]
	rc := preproc_linear_f32(a, 1, 1, b, unsafe { nil }, 1, out.data)
	assert rc == 0
	return math.f32_bits(out[0])
}

fn test_cpu_ftz_daz_restores_caller_subnormals() {
	// Route probe multiply through a separate C TU so GCC/Clang cannot CSE across MXCSR changes.
	mut probe_a := [math.f32_from_bits(u32(0x00800000))] // smallest positive normal (2^-126)
	mut probe_b := [f32(0.5)]
	sub_before := eval_subnormal_mul_bits(probe_a.data, probe_b.data)
	assert sub_before == u32(0x00400000), 'caller IEEE subnormal pre-check failed: 0x${sub_before:08x}'

	// Exercise both single-threaded (out_d < 256) and thread-pool (out_d >= 256) paths
	// with BF16*F32 subnormal products (1e-20 * 1e-20 = 1e-40) mixed with a normal term.
	in_d := 8
	mut x := [f32(1e-20), 1e-20, 1e-20, 1e-20, 1.0, 0.0, 0.0, 0.0]
	bf_tiny := f32_to_bf16_u16(f32(1e-20))
	bf_one := f32_to_bf16_u16(f32(1.0))

	for out_d in [4, 260] {
		mut w := []u16{len: out_d * in_d}
		for r := 0; r < out_d; r++ {
			for c := 0; c < 4; c++ {
				w[r * in_d + c] = bf_tiny
			}
			w[r * in_d + 4] = if r == out_d - 1 { bf_one } else { u16(0) }
		}
		mut out := []f32{len: out_d}
		cpu_bf16_gemv(w.data, x.data, out.data, i32(out_d), i32(in_d))
		sub_after_gemv := eval_subnormal_mul_bits(probe_a.data, probe_b.data)
		assert sub_after_gemv == sub_before, 'cpu_bf16_gemv(out_d=${out_d}) leaked FTZ/DAZ: 0x${sub_after_gemv:08x}'
		$if amd64 || arm64 {
			$if !tinyc {
				assert out[0] == f32(0.0), 'expected FTZ flush to exact 0.0 for out_d=${out_d}, got ${out[0]} (bits=0x${math.f32_bits(out[0]):08x})'
			}
		}
		assert math.is_finite(f64(out[0])) && math.abs(f64(out[0])) < 1e-30
		assert math.abs(f64(out[out_d - 1] - 1.0)) < 1e-5

		if out_d >= 256 {
			arg := cpu_bf16_argmax(w.data, x.data, i32(out_d), i32(in_d))
			sub_after_arg := eval_subnormal_mul_bits(probe_a.data, probe_b.data)
			assert sub_after_arg == sub_before, 'cpu_bf16_argmax leaked FTZ/DAZ: 0x${sub_after_arg:08x}'
			assert arg == i32(out_d - 1), 'expected argmax=${out_d - 1}, got ${arg}'
		}
	}

	// Strict IEEE subnormal accuracy in cpu_fast_invsqrt_f32 must remain intact post-GEMV.
	sub_x := math.f32_from_bits(1)
	got := f64(cpu_fast_invsqrt_f32(sub_x))
	want := 1.0 / math.sqrt(f64(sub_x))
	assert math.abs(got - want) / want < 1e-6
}
