// Scope: Analytic identities and numerical stability for YaRN attention scaling and CPU softplus.
// Targets: yarn_attn_factor monotonicity and cpu_softplus at extreme negative/positive inputs.
// Invariants: no underflow cancellation at -80 and no overflow at +80 within tight floating-point tolerance.
module qwen4

import math
import model.cpu

fn approx_eq_f32(a f32, b f32, tol f32) bool {
	return math.abs(f64(a) - f64(b)) <= f64(tol)
}

fn test_yarn_attn_factor_identities_and_monotonicity() {
	m_one := Qwen4ExpModel{
		yarn_fac: f32(1.0)
	}
	assert m_one.yarn_attn_factor() == f32(1.0)

	m_sub := Qwen4ExpModel{
		yarn_fac: f32(0.5)
	}
	assert m_sub.yarn_attn_factor() == f32(1.0)

	m_1p5 := Qwen4ExpModel{
		yarn_fac: f32(1.5)
	}
	got_1p5 := m_1p5.yarn_attn_factor()
	want_1p5 := f32(0.1 * math.log(1.5) + 1.0)
	assert approx_eq_f32(got_1p5, want_1p5, f32(1e-6))
	assert approx_eq_f32(got_1p5, f32(1.0405465), f32(1e-6))

	factors := [f32(1.0), f32(1.01), f32(1.1), f32(1.5), f32(2.0), f32(4.0), f32(8.0), f32(16.0),
		f32(32.0), f32(64.0)]
	mut prev := f32(0.0)
	for i, fac in factors {
		m := Qwen4ExpModel{
			yarn_fac: fac
		}
		v := m.yarn_attn_factor()
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
		if i > 0 {
			assert v > prev
		}
		prev = v
	}
}

fn test_cpu_softplus_analytic_and_stability() {
	xs := [f32(-80.0), f32(-30.0), f32(-1.0), f32(0.0), f32(1.0), f32(30.0), f32(80.0)]
	for x in xs {
		got := cpu.cpu_softplus(x)
		assert !math.is_nan(f64(got))
		assert !math.is_inf(f64(got), 0)
		assert got > f32(0.0)

		xf := f64(x)
		want := if xf <= 0.0 {
			f32(math.log1p(math.exp(xf)))
		} else {
			f32(xf + math.log1p(math.exp(-xf)))
		}
		if xf >= -10.0 && xf <= 10.0 {
			direct := f32(math.log(1.0 + math.exp(xf)))
			assert approx_eq_f32(got, direct, f32(1e-6))
		}
		rel_err := math.abs(f64(got) - f64(want)) / math.max(math.abs(f64(want)), 1e-38)
		assert rel_err <= 1e-6
	}

	// Verify no underflow cancellation at x = -80.0 and no overflow at x = 80.0.
	sp_neg80 := cpu.cpu_softplus(f32(-80.0))
	assert sp_neg80 > f32(1e-36) && sp_neg80 < f32(1e-34)
	sp_pos80 := cpu.cpu_softplus(f32(80.0))
	assert approx_eq_f32(sp_pos80, f32(80.0), f32(1e-6))
}
