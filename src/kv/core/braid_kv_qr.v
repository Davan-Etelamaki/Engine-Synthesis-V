module core

import math

// Orthonormal shifted Legendre + Givens QR-RLS compute predictor with
// 2-guard-cell CA-CFAR and Mahalanobis-leverage covariate-vs-concept drift gate.

const braid_rls_default_l_star = 64
const braid_rls_default_lambda = 0.96
const braid_rls_p_init = 1.0e4
const braid_rls_p_trace_max = 1.0e8
const braid_rls_p_diag_min = 1.0e-9
const braid_rls_theta_bound = 1.0e9
const braid_rls_warmup_steps = 12
const braid_rls_ewma_alpha = 0.15
const braid_rls_shift_consec = 3
const braid_qr_dim = 5
const braid_qr_r_init = 0.01
const braid_qr_r_diag_min = 0.01
const braid_qr_r_diag_max = 1.0e4
const braid_cfar_window = 16
const braid_cfar_guard = 2
const braid_cfar_train = 8
const braid_cfar_alpha = 4.5
const braid_cov_leverage_thresh = 1.2
const braid_default_p_max = 393216.0
const braid_default_p_pivot = 1024.0
const braid_decode_s_max = 64.0
const braid_decode_s_pivot = 8.0
const braid_prefill_s_max = 8192.0
const braid_prefill_s_pivot = 128.0
const braid_sqrt3 = 1.7320508075688772
const braid_sqrt5 = 2.23606797749979

pub struct BraidRlsPhase {
pub mut:
	theta            [4]f64
	cov              [16]f64
	qr_r             [25]f64
	qr_z             [5]f64
	qr_theta         [5]f64
	cfar_hist        [16]f64
	cfar_count       int
	cfar_head        int
	shock_x          [10]f64
	shock_y          [2]f64
	shock_count      int
	bias_ewma        f64
	bias_mad         f64
	consec_outliers  int
	outlier_sign     int
	warmup_seen      int
	drift_resets     u64
	covariate_adapts u64
	obs_count        u64
	domain_p_max     f64 = braid_default_p_max
	domain_s_max     f64 = braid_decode_s_max
	is_prefill       bool
	qr_ready         bool
	initialized      bool
}

fn braid_rls_reset_cov(mut phase BraidRlsPhase) {
	phase.cov = [16]f64{}
	phase.cov[0] = braid_rls_p_init
	phase.cov[5] = braid_rls_p_init
	phase.cov[10] = braid_rls_p_init
	phase.cov[15] = braid_rls_p_init
}

fn braid_qr_reset_factor(mut phase BraidRlsPhase, theta0 [5]f64) {
	phase.qr_r = [25]f64{}
	for i := 0; i < braid_qr_dim; i++ {
		phase.qr_r[i * braid_qr_dim + i] = braid_qr_r_init
		phase.qr_z[i] = braid_qr_r_init * theta0[i]
		phase.qr_theta[i] = theta0[i]
	}
	phase.qr_ready = true
	braid_qr_sync_compat_state(mut phase)
}

fn braid_domain_limits(is_prefill bool) (f64, f64, f64, f64) {
	if is_prefill {
		return braid_default_p_max, braid_default_p_pivot, braid_prefill_s_max, braid_prefill_s_pivot
	}
	return braid_default_p_max, braid_default_p_pivot, braid_decode_s_max, braid_decode_s_pivot
}

fn braid_log_map_unit(val f64, pivot f64, max_val f64) f64 {
	denom := math.log1p(max_val / pivot)
	if denom <= 1e-12 {
		return 0.0
	}
	scaled := 2.0 * (math.log1p(val / pivot) / denom) - 1.0
	return braid_clamp_f64(scaled, -1.0, 2.0)
}

// Orthonormal shifted Legendre basis over log1p-scaled [0..393216] context
// so p > 20K and s > 1280 remain strictly distinct without saturation.
fn braid_legendre_features(prefix_toks int, suffix_toks int, is_prefill bool) [5]f64 {
	p_max, p_piv, s_max, s_piv := braid_domain_limits(is_prefill)
	p := math.max(0.0, f64(prefix_toks))
	s := math.max(0.0, f64(suffix_toks))
	up := braid_log_map_unit(p, p_piv, p_max)
	us := braid_log_map_unit(s, s_piv, s_max)
	return [
		1.0,
		braid_sqrt3 * us,
		0.5 * braid_sqrt5 * (3.0 * us * us - 1.0),
		braid_sqrt3 * up,
		3.0 * up * us,
	]!
}

fn braid_legendre_dot(theta [5]f64, x [5]f64) f64 {
	return theta[0] * x[0] + theta[1] * x[1] + theta[2] * x[2] + theta[3] * x[3] + theta[4] * x[4]
}

fn braid_rls_init_phase_mode(a f64, b f64, c f64, d f64, is_prefill bool) BraidRlsPhase {
	p_max, p_piv, s_max, s_piv := braid_domain_limits(is_prefill)
	p_mid := p_piv * (math.sqrt(1.0 + p_max / p_piv) - 1.0)
	s_mid := s_piv * (math.sqrt(1.0 + s_max / s_piv) - 1.0)
	theta0 := [
		d + c * s_mid + b * s_mid * s_mid + a * p_mid * s_mid,
		0.0,
		0.0,
		0.0,
		0.0,
	]!
	mut ph := BraidRlsPhase{
		initialized:  true
		is_prefill:   is_prefill
		domain_p_max: p_max
		domain_s_max: s_max
	}
	braid_rls_reset_cov(mut ph)
	braid_qr_reset_factor(mut ph, theta0)
	return ph
}

fn braid_is_finite(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn braid_clamp_f64(v f64, lo f64, hi f64) f64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

fn braid_cfar_threshold(phase &BraidRlsPhase, y_hat f64) f64 {
	mut sum_abs := 0.0
	mut used := 0
	if phase.cfar_count > braid_cfar_guard {
		avail := phase.cfar_count - braid_cfar_guard
		n := if avail < braid_cfar_train { avail } else { braid_cfar_train }
		for k := 0; k < n; k++ {
			idx := (phase.cfar_head - 1 - braid_cfar_guard - k + braid_cfar_window * 2) % braid_cfar_window
			sum_abs += math.abs(phase.cfar_hist[idx])
			used++
		}
	}
	cfar_mean := if used > 0 { sum_abs / f64(used) } else { 0.0 }
	ewma_floor := if phase.bias_mad > 0.0 { phase.bias_mad } else { 0.0 }
	rel_floor := 0.02 * math.max(y_hat, 1.0)
	noise_floor := math.max(rel_floor, math.max(cfar_mean, ewma_floor))
	return braid_cfar_alpha * noise_floor
}

fn braid_cfar_push(mut phase BraidRlsPhase, err f64) {
	phase.cfar_hist[phase.cfar_head] = err
	phase.cfar_head = (phase.cfar_head + 1) % braid_cfar_window
	if phase.cfar_count < braid_cfar_window {
		phase.cfar_count++
	}
}

fn braid_qr_invert_r(r [25]f64) ([25]f64, bool) {
	mut inv := [25]f64{}
	for i := braid_qr_dim - 1; i >= 0; i-- {
		diag := r[i * braid_qr_dim + i]
		if !braid_is_finite(diag) || math.abs(diag) < 1e-12 {
			return inv, false
		}
		inv[i * braid_qr_dim + i] = 1.0 / diag
		for j := i + 1; j < braid_qr_dim; j++ {
			mut s := 0.0
			for k := i + 1; k <= j; k++ {
				s += r[i * braid_qr_dim + k] * inv[k * braid_qr_dim + j]
			}
			inv[i * braid_qr_dim + j] = -s / diag
		}
	}
	return inv, true
}

fn braid_qr_sync_compat_state(mut phase BraidRlsPhase) {
	for i := 0; i < 4; i++ {
		phase.theta[i] = braid_clamp_f64(phase.qr_theta[i], -braid_rls_theta_bound,
			braid_rls_theta_bound)
	}
	r_inv, ok := braid_qr_invert_r(phase.qr_r)
	if !ok {
		braid_rls_reset_cov(mut phase)
		return
	}
	mut trace := 0.0
	for i := 0; i < 4; i++ {
		for j := i; j < 4; j++ {
			mut s := 0.0
			for k := j; k < braid_qr_dim; k++ {
				s += r_inv[i * braid_qr_dim + k] * r_inv[j * braid_qr_dim + k]
			}
			if !braid_is_finite(s) {
				braid_rls_reset_cov(mut phase)
				return
			}
			phase.cov[i * 4 + j] = s
			phase.cov[j * 4 + i] = s
		}
		trace += phase.cov[i * 4 + i]
	}
	if trace > braid_rls_p_trace_max && braid_is_finite(trace) {
		scale := braid_rls_p_trace_max / trace
		for i := 0; i < 16; i++ {
			phase.cov[i] *= scale
		}
	}
	for i := 0; i < 4; i++ {
		if phase.cov[i * 4 + i] < braid_rls_p_diag_min {
			phase.cov[i * 4 + i] = braid_rls_p_diag_min
		}
	}
}

fn braid_qr_backsolve(phase &BraidRlsPhase) ([5]f64, bool) {
	mut theta := [5]f64{}
	for i := braid_qr_dim - 1; i >= 0; i-- {
		diag := phase.qr_r[i * braid_qr_dim + i]
		if !braid_is_finite(diag) || math.abs(diag) < 1e-12 {
			return theta, false
		}
		mut s := phase.qr_z[i]
		for j := i + 1; j < braid_qr_dim; j++ {
			s -= phase.qr_r[i * braid_qr_dim + j] * theta[j]
		}
		val := s / diag
		if !braid_is_finite(val) {
			return theta, false
		}
		theta[i] = braid_clamp_f64(val, -braid_rls_theta_bound, braid_rls_theta_bound)
	}
	return theta, true
}

// Compute whitened Mahalanobis leverage h = ||R^{-T} x||^2 via forward substitution.
fn braid_qr_leverage(phase &BraidRlsPhase, x [5]f64) f64 {
	mut v := [5]f64{}
	mut norm_sq := 0.0
	for i := 0; i < braid_qr_dim; i++ {
		diag := phase.qr_r[i * braid_qr_dim + i]
		if !braid_is_finite(diag) || math.abs(diag) < 1e-12 {
			return 0.0
		}
		mut s := x[i]
		for j := 0; j < i; j++ {
			s -= phase.qr_r[j * braid_qr_dim + i] * v[j]
		}
		vi := s / diag
		if !braid_is_finite(vi) {
			return 0.0
		}
		v[i] = vi
		norm_sq += vi * vi
	}
	return norm_sq
}

fn braid_qr_givens_ingest(mut phase BraidRlsPhase, x [5]f64, y f64, sqrt_lambda f64) bool {
	for i := 0; i < braid_qr_dim; i++ {
		for j := i; j < braid_qr_dim; j++ {
			phase.qr_r[i * braid_qr_dim + j] *= sqrt_lambda
		}
		phase.qr_z[i] *= sqrt_lambda
		if phase.qr_r[i * braid_qr_dim + i] < braid_qr_r_diag_min {
			phase.qr_r[i * braid_qr_dim + i] = braid_qr_r_diag_min
		}
	}
	mut row := x
	mut rhs := y
	for i := 0; i < braid_qr_dim; i++ {
		a := phase.qr_r[i * braid_qr_dim + i]
		b := row[i]
		if math.abs(b) <= 1e-15 {
			continue
		}
		hyp := math.hypot(a, b)
		if !braid_is_finite(hyp) || hyp <= 1e-15 {
			return false
		}
		c := a / hyp
		s := b / hyp
		phase.qr_r[i * braid_qr_dim + i] = hyp
		row[i] = 0.0
		for j := i + 1; j < braid_qr_dim; j++ {
			rij := phase.qr_r[i * braid_qr_dim + j]
			rj := row[j]
			phase.qr_r[i * braid_qr_dim + j] = c * rij + s * rj
			row[j] = -s * rij + c * rj
		}
		zi := phase.qr_z[i]
		phase.qr_z[i] = c * zi + s * rhs
		rhs = -s * zi + c * rhs
	}
	for i := 0; i < braid_qr_dim; i++ {
		d := phase.qr_r[i * braid_qr_dim + i]
		if !braid_is_finite(d) || d < braid_qr_r_diag_min {
			phase.qr_r[i * braid_qr_dim + i] = braid_qr_r_diag_min
		} else if d > braid_qr_r_diag_max {
			scale := braid_qr_r_diag_max / d
			for j := i; j < braid_qr_dim; j++ {
				phase.qr_r[i * braid_qr_dim + j] *= scale
			}
			phase.qr_z[i] *= scale
		}
	}
	theta, ok := braid_qr_backsolve(phase)
	if !ok {
		return false
	}
	phase.qr_theta = theta
	return true
}

fn braid_qr_upper_vec(r [25]f64, v [5]f64) [5]f64 {
	mut out := [5]f64{}
	for i := 0; i < braid_qr_dim; i++ {
		for j := i; j < braid_qr_dim; j++ {
			out[i] += r[i * braid_qr_dim + j] * v[j]
		}
	}
	return out
}

fn braid_qr_lower_vec(r [25]f64, v [5]f64) [5]f64 {
	mut out := [5]f64{}
	for j := 0; j < braid_qr_dim; j++ {
		for i := 0; i <= j; i++ {
			out[j] += r[i * braid_qr_dim + j] * v[i]
		}
	}
	return out
}

fn braid_qr_power_norm(r [25]f64, transpose_first bool) f64 {
	mut v := [5]f64{init: 0.4472135954999579}
	mut lam := 1.0
	for _ in 0 .. 20 {
		w := if transpose_first {
			braid_qr_upper_vec(r, braid_qr_lower_vec(r, v))
		} else {
			braid_qr_lower_vec(r, braid_qr_upper_vec(r, v))
		}
		mut sq := 0.0
		for j := 0; j < braid_qr_dim; j++ {
			sq += w[j] * w[j]
		}
		nrm := math.sqrt(sq)
		if !braid_is_finite(nrm) || nrm <= 1e-18 {
			return 0.0
		}
		lam = nrm
		for j := 0; j < braid_qr_dim; j++ {
			v[j] = w[j] / nrm
		}
	}
	return lam
}

fn braid_qr_cond_sq(phase &BraidRlsPhase) f64 {
	lam_max := braid_qr_power_norm(phase.qr_r, false)
	r_inv, ok := braid_qr_invert_r(phase.qr_r)
	if !ok || lam_max <= 0.0 {
		return 1.0e12
	}
	inv_lam_min := braid_qr_power_norm(r_inv, true)
	return if inv_lam_min <= 0.0 { 1.0e12 } else { lam_max * inv_lam_min }
}

fn braid_qr_rls_update_phase(mut phase BraidRlsPhase, x [5]f64, y f64, lambda f64) bool {
	if !braid_is_finite(lambda) || lambda <= 1e-9 || lambda > 1.0 || !braid_is_finite(y) {
		braid_qr_reset_factor(mut phase, [5]f64{})
		return false
	}
	if !phase.qr_ready {
		braid_qr_reset_factor(mut phase, [5]f64{})
	}
	sqrt_lambda := math.sqrt(lambda)
	y_lin := braid_legendre_dot(phase.qr_theta, x)
	y_hat := math.max(0.0, y_lin + phase.bias_ewma)
	err := y - y_hat
	if !braid_is_finite(err) || !braid_is_finite(y_hat) {
		braid_qr_reset_factor(mut phase, [5]f64{})
		return false
	}
	cfar_t := braid_cfar_threshold(phase, y_hat)
	in_warmup := phase.warmup_seen < braid_rls_warmup_steps
	mut y_eff := y
	if !in_warmup && math.abs(err) > cfar_t {
		leverage := braid_qr_leverage(phase, x)
		if leverage > braid_cov_leverage_thresh {
			// Covariate shift (OOD high-leverage point): adapt smoothly without resetting R.
			phase.covariate_adapts++
			phase.consec_outliers = 0
			phase.outlier_sign = 0
			phase.shock_count = 0
			if math.abs(err) > 6.0 * cfar_t {
				y_eff = y_hat + braid_clamp_f64(err, -6.0 * cfar_t, 6.0 * cfar_t)
			}
		} else {
			sign := if err >= 0.0 { 1 } else { -1 }
			if sign == phase.outlier_sign {
				phase.consec_outliers++
			} else {
				phase.outlier_sign = sign
				phase.consec_outliers = 1
				phase.shock_count = 0
			}
			// Reject isolated spikes (incl. 2 back-to-back); replay buffered shock on step 3.
			if phase.consec_outliers < braid_rls_shift_consec {
				if phase.shock_count < 2 {
					base := phase.shock_count * braid_qr_dim
					for k := 0; k < braid_qr_dim; k++ {
						phase.shock_x[base + k] = x[k]
					}
					phase.shock_y[phase.shock_count] = y
					phase.shock_count++
				}
				return false
			}
			// Confirmed concept drift: reset QR factor and replay buffered shock samples.
			phase.drift_resets++
			saved_n := phase.shock_count
			saved_x := phase.shock_x
			saved_y := phase.shock_y
			braid_qr_reset_factor(mut phase, [5]f64{})
			phase.bias_ewma = 0.0
			phase.bias_mad = 0.0
			phase.cfar_count = 0
			phase.cfar_head = 0
			phase.warmup_seen = 0
			phase.consec_outliers = 0
			phase.outlier_sign = 0
			phase.shock_count = 0
			for si := 0; si < saved_n; si++ {
				mut sx := [5]f64{}
				for k := 0; k < braid_qr_dim; k++ {
					sx[k] = saved_x[si * braid_qr_dim + k]
				}
				prev_pred := braid_legendre_dot(phase.qr_theta, sx)
				if braid_qr_givens_ingest(mut phase, sx, saved_y[si], sqrt_lambda) {
					s_err := saved_y[si] - prev_pred
					if braid_is_finite(s_err) {
						braid_cfar_push(mut phase, s_err)
						phase.bias_mad = 0.8 * phase.bias_mad +
							0.2 * math.min(math.abs(s_err), 0.5 * math.max(saved_y[si], 1.0))
					}
					phase.warmup_seen++
					phase.obs_count++
				}
			}
		}
	} else {
		phase.consec_outliers = 0
		phase.outlier_sign = 0
		phase.shock_count = 0
	}
	if !braid_qr_givens_ingest(mut phase, x, y_eff, sqrt_lambda) {
		braid_qr_reset_factor(mut phase, [5]f64{})
		return false
	}
	if phase.obs_count > 0 && phase.obs_count % 16 == 0 {
		cond_sq := braid_qr_cond_sq(&phase)
		if !braid_is_finite(cond_sq) || cond_sq > 1.0e8 {
			for i := 0; i < braid_qr_dim; i++ {
				if phase.qr_r[i * braid_qr_dim + i] < 0.05 {
					phase.qr_r[i * braid_qr_dim + i] = 0.05
				}
			}
			th, ok := braid_qr_backsolve(&phase)
			if ok {
				phase.qr_theta = th
			}
		}
	}
	braid_qr_sync_compat_state(mut phase)
	post_err := y_eff - braid_legendre_dot(phase.qr_theta, x)
	if braid_is_finite(post_err) {
		clamped_post := braid_clamp_f64(post_err, -cfar_t, cfar_t)
		phase.bias_ewma = braid_clamp_f64((1.0 - braid_rls_ewma_alpha) * phase.bias_ewma +
			braid_rls_ewma_alpha * clamped_post, -braid_rls_theta_bound, braid_rls_theta_bound)
	}
	if in_warmup {
		phase.bias_mad = 0.8 * phase.bias_mad + 0.2 * math.min(math.abs(err), 0.5 * math.max(y, 1.0))
	} else {
		phase.bias_mad = (1.0 - braid_rls_ewma_alpha) * phase.bias_mad +
			braid_rls_ewma_alpha * math.min(math.abs(err), cfar_t)
	}
	braid_cfar_push(mut phase, err)
	phase.warmup_seen++
	phase.obs_count++
	return true
}
