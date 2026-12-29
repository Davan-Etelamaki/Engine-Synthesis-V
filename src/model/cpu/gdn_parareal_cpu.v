module cpu

import math

pub const gdn_parareal_max_batch = 6
pub const gdn_optimistic_backup_lam_thresh = f32(0.05)

pub struct GdnOptimisticResult {
pub:
	y0           f32
	y1           f32
	m1_recovered []f32
	m2           []f32
	used_backup  bool
}

fn gdn_fine_step_f64_into(state []f64, s_off int, k []f32, q []f32, v f32, decay f32, beta f32, mut next_s []f64, n_off int) (f64, f64) {
	dim := k.len
	mut kv := f64(0.0)
	for i := 0; i < dim; i++ {
		ds := state[s_off + i] * f64(decay)
		next_s[n_off + i] = ds
		kv += ds * f64(k[i])
	}
	delta := (f64(v) - kv) * f64(beta)
	mut y := f64(0.0)
	for i := 0; i < dim; i++ {
		ns := next_s[n_off + i] + delta * f64(k[i])
		next_s[n_off + i] = ns
		y += ns * f64(q[i])
	}
	return y, delta
}

pub fn gdn_fine_step_f64(state []f64, k []f32, q []f32, v f32, decay f32, beta f32) ([]f64, f64, f64) {
	mut next_s := []f64{len: state.len}
	y, delta := gdn_fine_step_f64_into(state, 0, k, q, v, decay, beta, mut next_s, 0)
	return next_s, y, delta
}

fn gdn_coarse_step_f64_into(state []f64, s_off int, dim int, decay f32, mut out []f64, o_off int) {
	df := f64(decay)
	for i := 0; i < dim; i++ {
		out[o_off + i] = state[s_off + i] * df
	}
}

// gdn_optimistic_b2_cpu performs optimistic M0->M2 GDN B=2 update on CPU with
// real M2->M1 recovery: restores m1_backup when d1 < 0.05, and performs exact
// rank-1 inverse undo M1 = (M2 - delta1 * k1) / d1 when d1 >= 0.05 (A1-#50).
pub fn gdn_optimistic_b2_cpu(m0 []f32, k0 []f32, q0 []f32, v0 f32, d0 f32, b0 f32, k1 []f32, q1 []f32, v1 f32, d1 f32, b1 f32) !GdnOptimisticResult {
	dim := m0.len
	if dim == 0 || k0.len != dim || q0.len != dim || k1.len != dim || q1.len != dim {
		return error('gdn_optimistic_b2_cpu: invalid/mismatched dims')
	}
	if !math.is_finite(f64(d0)) || !math.is_finite(f64(d1)) || !math.is_finite(f64(b0))
		|| !math.is_finite(f64(b1)) || !math.is_finite(f64(v0)) || !math.is_finite(f64(v1)) {
		return error('gdn_optimistic_b2_cpu: non-finite gate or value parameter')
	}
	mut s0 := []f64{len: dim}
	for i := 0; i < dim; i++ {
		s0[i] = f64(m0[i])
	}

	s1, y0, _ := gdn_fine_step_f64(s0, k0, q0, v0, d0, b0)
	mut used_backup := false
	mut m1_backup := []f32{}
	if d1 < gdn_optimistic_backup_lam_thresh {
		used_backup = true
		m1_backup = []f32{len: dim}
		for i := 0; i < dim; i++ {
			m1_backup[i] = f32(s1[i])
		}
	}

	s2, y1, delta1 := gdn_fine_step_f64(s1, k1, q1, v1, d1, b1)
	mut m2 := []f32{len: dim}
	for i := 0; i < dim; i++ {
		m2[i] = f32(s2[i])
	}

	mut m1_rec := []f32{len: dim}
	if used_backup {
		m1_rec = m1_backup.clone()
	} else {
		if math.abs(f64(d1)) < 1e-12 {
			return error('gdn_optimistic_b2_cpu: cannot invert near-zero decay d1=${d1}')
		}
		inv_d1 := 1.0 / f64(d1)
		for i := 0; i < dim; i++ {
			val := (s2[i] - delta1 * f64(k1[i])) * inv_d1
			if !math.is_finite(val) {
				return error('gdn_optimistic_b2_cpu: non-finite recovered state at dim ${i}')
			}
			m1_rec[i] = f32(val)
		}
	}
	return GdnOptimisticResult{
		y0:           f32(y0)
		y1:           f32(y1)
		m1_recovered: m1_rec
		m2:           m2
		used_backup:  used_backup
	}
}

// gdn_parareal_step_cpu runs a genuine coarse-predictor + fine-residual Parareal
// iteration loop across B<=6 tokens until convergence <= tol vs exact fixed point.
// Returns (ys, m_final, iters). Fails loudly if max_iters is exceeded.
pub fn gdn_parareal_step_cpu(m0 []f32, ks [][]f32, qs [][]f32, vs []f32, decays []f32, betas []f32, max_iters int, tol f64) !([]f32, []f32, int) {
	b_len := ks.len
	if b_len <= 0 || b_len > gdn_parareal_max_batch {
		return error('gdn_parareal_step_cpu: batch ${b_len} out of range [1, ${gdn_parareal_max_batch}]')
	}
	if qs.len != b_len || vs.len != b_len || decays.len != b_len || betas.len != b_len {
		return error('gdn_parareal_step_cpu: input length mismatch')
	}
	if max_iters <= 0 || !math.is_finite(tol) || tol <= 0.0 {
		return error('gdn_parareal_step_cpu: invalid convergence params (max_iters=${max_iters}, tol=${tol})')
	}
	dim := m0.len
	if dim == 0 {
		return error('gdn_parareal_step_cpu: empty state')
	}
	for t := 0; t < b_len; t++ {
		if ks[t].len != dim || qs[t].len != dim {
			return error('gdn_parareal_step_cpu: vector dim mismatch at token ${t}')
		}
	}

	// Preallocate flat contiguous Parareal work buffers once outside all loops.
	mut s_cur := []f64{len: (b_len + 1) * dim}
	mut s_next := []f64{len: (b_len + 1) * dim}
	mut f_prev := []f64{len: b_len * dim}
	mut g_prev := []f64{len: b_len * dim}
	mut g_new := []f64{len: dim}
	mut m_final := []f32{len: dim}
	mut ys := []f32{len: b_len}

	// Initial coarse predictor sweep G(S).
	for i := 0; i < dim; i++ {
		v0 := f64(m0[i])
		s_cur[i] = v0
		s_next[i] = v0
	}
	for t := 0; t < b_len; t++ {
		gdn_coarse_step_f64_into(s_cur, t * dim, dim, decays[t], mut s_cur, (t + 1) * dim)
	}

	for iter := 1; iter <= max_iters; iter++ {
		// Fine sweep on previous iterates (embarrassingly parallel across t in hardware).
		for t := 0; t < b_len; t++ {
			off := t * dim
			y_t, _ := gdn_fine_step_f64_into(s_cur, off, ks[t], qs[t], vs[t], decays[t], betas[t],
				mut f_prev, off)
			gdn_coarse_step_f64_into(s_cur, off, dim, decays[t], mut g_prev, off)
			ys[t] = f32(y_t)
		}

		// Serial Parareal correction: S_{t+1}^{k+1} = G(S_t^{k+1}) + F(S_t^k) - G(S_t^k).
		mut max_delta := f64(0.0)
		for t := 0; t < b_len; t++ {
			off := t * dim
			next_off := (t + 1) * dim
			gdn_coarse_step_f64_into(s_next, off, dim, decays[t], mut g_new, 0)
			for i := 0; i < dim; i++ {
				val := g_new[i] + f_prev[off + i] - g_prev[off + i]
				s_next[next_off + i] = val
				d := math.abs(val - s_cur[next_off + i])
				if d > max_delta {
					max_delta = d
				}
			}
		}
		for idx := dim; idx < (b_len + 1) * dim; idx++ {
			s_cur[idx] = s_next[idx]
		}
		if max_delta <= tol {
			tail_off := b_len * dim
			for i := 0; i < dim; i++ {
				m_final[i] = f32(s_cur[tail_off + i])
			}
			return ys, m_final, iter
		}
	}
	return error('gdn_parareal_step_cpu: failed to converge within ${max_iters} iterations (tol=${tol})')
}
