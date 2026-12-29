// Scope: CPU unit and analytical oracle tests for closed-form bounded-mixture logit bias.
// Targets: apply_bounded_mixture_bias_f32, bounded_mixture_softplus_f64.
// Invariants: mixture probability parity <= 1e-5, max log-ratio <= -log(1-alpha)+1e-5,
//   alpha>0.5 argmax dominance, extreme d regimes, mask/stop fail-closed skip, sabotage RED.
module nemochonk

import math

fn ref_softmax_f64(logits []f32, bitmask []u32) []f64 {
	mut m := math.inf(-1)
	for i, zf in logits {
		if bitmask.len > 0 && ((bitmask[i >> 5] >> u32(i & 31)) & u32(1)) == 0 {
			continue
		}
		z := f64(zf)
		if !math.is_nan(z) && !math.is_inf(z, 0) && z > m {
			m = z
		}
	}
	mut sum_e := 0.0
	mut p := []f64{len: logits.len}
	for i, zf in logits {
		if bitmask.len > 0 && ((bitmask[i >> 5] >> u32(i & 31)) & u32(1)) == 0 {
			continue
		}
		z := f64(zf)
		if !math.is_nan(z) && !math.is_inf(z, 0) {
			e := math.exp(z - m)
			p[i] = e
			sum_e += e
		}
	}
	for i := 0; i < p.len; i++ {
		p[i] /= sum_e
	}
	return p
}

fn f32_bits_equal(a []f32, b []f32) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if math.f32_bits(a[i]) != math.f32_bits(b[i]) {
			return false
		}
	}
	return true
}

struct MixtureCheckSummary {
	skipped      bool
	untouched_ok bool
	max_p_err    f64
	max_kl_ratio f64
	argmax_i     int
	entropy_err  f64
	top1_ok      bool
	top2_ok      bool
	p_stop_err   f64
}

fn check_mixture_invariants(base []f32, cand_id int, alpha f32, bitmask []u32, stops []i32) MixtureCheckSummary {
	mut got := base.clone()
	st := apply_bounded_mixture_bias_f32(mut got, cand_id, alpha, bitmask, stops) or {
		panic('unexpected error: ${err}')
	}
	mut untouched_ok := true
	for i := 0; i < base.len; i++ {
		if i != cand_id && math.f32_bits(got[i]) != math.f32_bits(base[i]) {
			untouched_ok = false
		}
	}
	p0 := ref_softmax_f64(base, bitmask)
	pa := ref_softmax_f64(got, bitmask)
	mut max_p_err := 0.0
	mut max_kl_ratio := math.inf(-1)
	mut argmax_i := 0
	mut argmax_v := -1.0
	for i := 0; i < base.len; i++ {
		if pa[i] > argmax_v {
			argmax_v = pa[i]
			argmax_i = i
		}
		target := (1.0 - f64(alpha)) * p0[i] + if i == cand_id { f64(alpha) } else { 0.0 }
		perr := math.abs(pa[i] - target)
		if perr > max_p_err {
			max_p_err = perr
		}
		if p0[i] > 1e-18 && pa[i] > 1e-18 {
			ratio := -math.log(pa[i]) + math.log(p0[i])
			if ratio > max_kl_ratio {
				max_kl_ratio = ratio
			}
		}
	}
	// Verify pre-bias analytical entropy, top1, top2, p_stop.
	mut ref_ent := 0.0
	mut ref_t1 := f32(math.inf(-1))
	mut ref_t2 := f32(math.inf(-1))
	mut ref_pstop := 0.0
	for i, zf in base {
		if bitmask.len > 0 && ((bitmask[i >> 5] >> u32(i & 31)) & u32(1)) == 0 {
			continue
		}
		if math.is_nan(f64(zf)) || math.is_inf(f64(zf), 0) {
			continue
		}
		if p0[i] > 0.0 {
			ref_ent += -p0[i] * math.log(p0[i])
		}
		if zf > ref_t1 {
			ref_t2 = ref_t1
			ref_t1 = zf
		} else if zf > ref_t2 {
			ref_t2 = zf
		}
		if bias_is_stop_id(i, stops) {
			ref_pstop += p0[i]
		}
	}
	return MixtureCheckSummary{
		skipped:      st.skipped
		untouched_ok: untouched_ok
		max_p_err:    max_p_err
		max_kl_ratio: max_kl_ratio
		argmax_i:     argmax_i
		entropy_err:  math.abs(st.entropy_h - ref_ent)
		top1_ok:      st.top1_logit == ref_t1
		top2_ok:      st.top2_logit == ref_t2
		p_stop_err:   math.abs(st.p_stop - ref_pstop)
	}
}

fn test_validation_rejects_bad_args() {
	mut logits := [f32(1.0), 2.0, 3.0]
	for bad_alpha in [f32(-0.1), f32(0.0), f32(1.0), f32(1.5), f32(math.nan()), f32(math.inf(1))] {
		mut did_err := false
		_ = apply_bounded_mixture_bias_f32(mut logits, 0, bad_alpha, []u32{}, []i32{}) or {
			did_err = true
			BoundedMixtureBiasStats{}
		}
		assert did_err
	}
	for bad_id in [-1, 3, 100] {
		mut did_err := false
		_ = apply_bounded_mixture_bias_f32(mut logits, bad_id, f32(0.5), []u32{}, []i32{}) or {
			did_err = true
			BoundedMixtureBiasStats{}
		}
		assert did_err
	}
	mut empty := []f32{}
	mut empty_err := false
	_ = apply_bounded_mixture_bias_f32(mut empty, 0, f32(0.5), []u32{}, []i32{}) or {
		empty_err = true
		BoundedMixtureBiasStats{}
	}
	assert empty_err
	// Truncated bitmask must fail closed.
	mut big := []f32{len: 64, init: f32(0.0)}
	mut bm_err := false
	_ = apply_bounded_mixture_bias_f32(mut big, 0, f32(0.5), [u32(0xffffffff)], []i32{}) or {
		bm_err = true
		BoundedMixtureBiasStats{}
	}
	assert bm_err
}

fn test_alpha_grid_and_post_temperature() {
	raw := [f32(-2.0), 0.5, 3.25, 1.75, -0.4, 2.1, -3.5, 0.0]
	temp := f32(0.7)
	mut post := []f32{len: raw.len}
	for i, v in raw {
		post[i] = v / temp
	}
	stops := [i32(2), i32(7)]
	for alpha in [f32(0.01), f32(0.51), f32(0.60), f32(0.75), f32(0.99)] {
		res := check_mixture_invariants(post, 4, alpha, []u32{}, stops)
		assert !res.skipped
		assert res.untouched_ok
		assert res.max_p_err <= 1e-5
		assert res.max_kl_ratio <= -math.log(1.0 - f64(alpha)) + 1e-5
		if alpha > 0.5 {
			assert res.argmax_i == 4
		}
		assert res.entropy_err <= 1e-5
		assert res.top1_ok && res.top2_ok
		assert res.p_stop_err <= 1e-5
	}
}

fn test_extreme_d_regimes_and_sabotage_overflow() {
	ds := [f64(-80.0), -40.0, -1.0, 0.0, 1.0, 40.0, 80.0]
	for d in ds {
		sp := bounded_mixture_softplus_f64(d)
		assert !math.is_nan(sp) && !math.is_inf(sp, 0) && sp > 0.0
		if d > 40.0 {
			assert sp == d
		} else if d < -40.0 {
			assert math.abs(sp - math.exp(d)) <= 1e-18
		} else {
			assert math.abs(sp - math.log1p(math.exp(d))) <= 1e-15
		}
	}
	// Construct logits matching d in {-80, -40, -1, 0, +1, +40, +80} at alpha=0.5.
	for d in ds {
		mut z := [f32(0.0), f32(-d)]
		st := apply_bounded_mixture_bias_f32(mut z, 1, f32(0.5), []u32{}, []i32{}) or {
			panic('unexpected error for d=${d}: ${err}')
		}
		assert !st.skipped
		assert !math.is_nan(st.delta_z) && !math.is_inf(st.delta_z, 0)
		assert !math.is_nan(f64(z[1])) && !math.is_inf(f64(z[1]), 0)
	}
	// Sabotage proof (a): naive log(1 + exp(d)) overflows to Inf at d=100 (f32) and d=800 (f64).
	naive_f32_bad := f32(math.log(1.0 + f64(f32(math.exp(100.0)))))
	assert math.is_inf(f64(naive_f32_bad), 1)
	naive_f64_bad := math.log(1.0 + math.exp(800.0))
	assert math.is_inf(naive_f64_bad, 1)
	safe_100 := bounded_mixture_softplus_f64(100.0)
	assert !math.is_inf(safe_100, 0) && !math.is_nan(safe_100) && safe_100 == 100.0
	safe_good := bounded_mixture_softplus_f64(800.0)
	assert !math.is_inf(safe_good, 0) && !math.is_nan(safe_good) && safe_good == 800.0
}

fn test_skip_masked_stop_and_nonfinite_and_sabotage() {
	base := [f32(1.0), 2.5, -1.0, 0.25, f32(math.inf(-1)), f32(math.nan())]
	bitmask := [u32(0b00111101)] // bit 1 is masked (0)
	orig := base.clone()

	// Masked token skipped bit-identically.
	mut b1 := base.clone()
	st1 := apply_bounded_mixture_bias_f32(mut b1, 1, f32(0.75), bitmask, []i32{}) or { panic(err) }
	assert st1.skipped
	assert f32_bits_equal(b1, orig)

	// Stop token skipped bit-identically.
	mut b2 := base.clone()
	st2 := apply_bounded_mixture_bias_f32(mut b2, 2, f32(0.75), bitmask, [i32(2)]) or { panic(err) }
	assert st2.skipped
	assert f32_bits_equal(b2, orig)

	// -inf and NaN candidate skipped bit-identically.
	mut b3 := base.clone()
	st3 := apply_bounded_mixture_bias_f32(mut b3, 4, f32(0.75), []u32{}, []i32{}) or { panic(err) }
	assert st3.skipped
	assert f32_bits_equal(b3, orig)

	mut b4 := base.clone()
	st4 := apply_bounded_mixture_bias_f32(mut b4, 5, f32(0.75), []u32{}, []i32{}) or { panic(err) }
	assert st4.skipped
	assert f32_bits_equal(b4, orig)

	// Sabotage proof (b): omitting bitmask/stop skip mutates the masked token (resurrection!).
	mut sab := base.clone()
	st_sab := apply_bounded_mixture_bias_f32(mut sab, 1, f32(0.75), []u32{}, []i32{}) or { panic(err) }
	assert !st_sab.skipped
	assert !f32_bits_equal(sab, orig)
}

fn test_realistic_vocab_152064() {
	vocab := 152064
	mut z := []f32{len: vocab}
	for i := 0; i < vocab; i++ {
		z[i] = f32(((i * 37) % 101) - 50) * f32(0.15)
	}
	z[1234] = f32(9.5)
	z[5678] = f32(8.25)
	bm_words := (vocab + 31) / 32
	mut bm := []u32{len: bm_words, init: u32(0xffffffff)}
	bm[42 >> 5] &= ~(u32(1) << u32(42 & 31))
	stops := [i32(151643), i32(151645)]
	res := check_mixture_invariants(z, 90000, f32(0.60), bm, stops)
	assert !res.skipped
	assert res.untouched_ok
	assert res.max_p_err <= 1e-5
	assert res.max_kl_ratio <= -math.log(1.0 - 0.60) + 1e-5
	assert res.argmax_i == 90000
	assert res.entropy_err <= 1e-5
	assert res.top1_ok && res.top2_ok
	assert res.p_stop_err <= 1e-5
	// Confirm masked id 42 stays skipped.
	mut z_skip := z.clone()
	st_skip := apply_bounded_mixture_bias_f32(mut z_skip, 42, f32(0.60), bm, stops) or { panic(err) }
	assert st_skip.skipped
	assert f32_bits_equal(z_skip, z)
}
