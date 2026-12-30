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
