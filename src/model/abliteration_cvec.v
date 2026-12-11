module model

import math

// D4-17: Runtime directional activation abliteration (dual-direction + Fisher-LDA +
// weight bake orthogonalization) & control/steering vectors (cvec).

pub struct AbliterationDirection {
pub:
	layer_idx       int
	primary_dir     []f32
	secondary_dir   []f32
	alpha_primary   f32 = 1.0
	alpha_secondary f32
}

pub struct ControlVectorLayer {
pub:
	layer_idx     int
	vec           []f32
	scale         f32 = 1.0
	norm_preserve bool = true
}

pub struct SteeringRuntime {
pub mut:
	enabled      bool
	abliteration []AbliterationDirection
	cvecs        []ControlVectorLayer
	applied_ops  u64
}

fn vec_dot_f32(a []f32, b []f32) f64 {
	mut s := f64(0.0)
	for i := 0; i < a.len; i++ {
		s += f64(a[i]) * f64(b[i])
	}
	return s
}

fn vec_norm_f32(a []f32) f64 {
	return math.sqrt(vec_dot_f32(a, a))
}

fn normalize_unit_vec(v []f32) ![]f32 {
	if v.len == 0 {
		return error('cannot normalize empty vector')
	}
	for x in v {
		if math.is_nan(x) || math.is_inf(x, 0) {
			return error('non-finite component in steering/abliteration vector')
		}
	}
	n := vec_norm_f32(v)
	if n <= 1e-12 {
		return error('zero-norm steering/abliteration vector')
	}
	mut u := []f32{len: v.len}
	for i := 0; i < v.len; i++ {
		u[i] = f32(f64(v[i]) / n)
	}
	return u
}

// compute_fisher_lda_direction computes regularized diagonal Fisher-LDA separating direction:
// w = normalize((mu_pos - mu_neg) / (var_pos + var_neg + reg_eps)).
pub fn compute_fisher_lda_direction(pos_acts [][]f32, neg_acts [][]f32, reg_eps f32) ![]f32 {
	if pos_acts.len == 0 || neg_acts.len == 0 {
		return error('Fisher-LDA requires non-empty positive and negative activation sets')
	}
	dim := pos_acts[0].len
	if dim == 0 {
		return error('Fisher-LDA requires non-zero hidden_dim')
	}
	eps := if reg_eps > 0.0 { f64(reg_eps) } else { 1e-4 }
	mut mu_p := []f64{len: dim}
	mut mu_n := []f64{len: dim}
	for row in pos_acts {
		if row.len != dim {
			return error('Fisher-LDA positive row dim mismatch')
		}
		for d := 0; d < dim; d++ {
			mu_p[d] += f64(row[d])
		}
	}
	for row in neg_acts {
		if row.len != dim {
			return error('Fisher-LDA negative row dim mismatch')
		}
		for d := 0; d < dim; d++ {
			mu_n[d] += f64(row[d])
		}
	}
	for d := 0; d < dim; d++ {
		mu_p[d] /= f64(pos_acts.len)
		mu_n[d] /= f64(neg_acts.len)
	}
	mut var_p := []f64{len: dim}
	mut var_n := []f64{len: dim}
	for row in pos_acts {
		for d := 0; d < dim; d++ {
			diff := f64(row[d]) - mu_p[d]
			var_p[d] += diff * diff
		}
	}
	for row in neg_acts {
		for d := 0; d < dim; d++ {
			diff := f64(row[d]) - mu_n[d]
			var_n[d] += diff * diff
		}
	}
	mut raw := []f32{len: dim}
	for d := 0; d < dim; d++ {
		vp := var_p[d] / f64(pos_acts.len)
		vn := var_n[d] / f64(neg_acts.len)
		raw[d] = f32((mu_p[d] - mu_n[d]) / (vp + vn + eps))
	}
	return normalize_unit_vec(raw)!
}

// apply_dual_abliteration removes primary and Gram-Schmidt-orthogonalized secondary directions:
// x' = x - a1*(x.u1)*u1 - a2*(x.u2_perp)*u2_perp.
// When a1 == a2 == 1.0, x' is exactly orthogonal to span(u1, u2) and ||x'||_2 <= ||x||_2.
pub fn apply_dual_abliteration(mut x []f32, dir AbliterationDirection) ! {
	if x.len == 0 || dir.primary_dir.len != x.len {
		return error('abliteration dimension mismatch: x=${x.len} primary=${dir.primary_dir.len}')
	}
	u1 := normalize_unit_vec(dir.primary_dir)!
	proj1 := vec_dot_f32(x, u1) * f64(dir.alpha_primary)
	for i := 0; i < x.len; i++ {
		x[i] = f32(f64(x[i]) - proj1 * f64(u1[i]))
	}
	if dir.secondary_dir.len > 0 && dir.alpha_secondary != 0.0 {
		if dir.secondary_dir.len != x.len {
			return error('secondary abliteration dim mismatch: ${dir.secondary_dir.len} != ${x.len}')
		}
		u2_raw := normalize_unit_vec(dir.secondary_dir)!
		// Gram-Schmidt orthogonalization against u1
		overlap := vec_dot_f32(u2_raw, u1)
		mut u2_perp := []f32{len: x.len}
		for i := 0; i < x.len; i++ {
			u2_perp[i] = f32(f64(u2_raw[i]) - overlap * f64(u1[i]))
		}
		if vec_norm_f32(u2_perp) > 1e-8 {
			u2 := normalize_unit_vec(u2_perp)!
			proj2 := vec_dot_f32(x, u2) * f64(dir.alpha_secondary)
			for i := 0; i < x.len; i++ {
				x[i] = f32(f64(x[i]) - proj2 * f64(u2[i]))
			}
		}
	}
}

// plan_weight_bake_orthogonalize computes W' = W - strength * (W u) u^T for offline/persistent
// weight baking. At strength == 1.0, W' u == 0 for every output row.
pub fn plan_weight_bake_orthogonalize(w_rows [][]f32, dir []f32, strength f32) ![][]f32 {
	if w_rows.len == 0 {
		return error('empty weight matrix for abliteration bake')
	}
	u := normalize_unit_vec(dir)!
	mut out := [][]f32{len: w_rows.len}
	for r := 0; r < w_rows.len; r++ {
		if w_rows[r].len != u.len {
			return error('weight row ${r} dim ${w_rows[r].len} != dir dim ${u.len}')
		}
		dot_wu := vec_dot_f32(w_rows[r], u) * f64(strength)
		mut row := []f32{len: u.len}
		for c := 0; c < u.len; c++ {
			row[c] = f32(f64(w_rows[r][c]) - dot_wu * f64(u[c]))
		}
		out[r] = row
	}
	return out
}

// apply_control_vector adds scale * cvec to x; when norm_preserve is true, rescales x' to ||x||_2.
pub fn apply_control_vector(mut x []f32, cv ControlVectorLayer) ! {
	if x.len == 0 || cv.vec.len != x.len {
		return error('cvec dimension mismatch: x=${x.len} vec=${cv.vec.len}')
	}
	for v in cv.vec {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('non-finite component in control vector')
		}
	}
	orig_norm := vec_norm_f32(x)
	for i := 0; i < x.len; i++ {
		x[i] = f32(f64(x[i]) + f64(cv.scale) * f64(cv.vec[i]))
	}
	if cv.norm_preserve && orig_norm > 1e-12 {
		new_norm := vec_norm_f32(x)
		if new_norm > 1e-12 {
			ratio := orig_norm / new_norm
			for i := 0; i < x.len; i++ {
				x[i] = f32(f64(x[i]) * ratio)
			}
		}
	}
}

pub fn (s &SteeringRuntime) is_active() bool {
	return s.enabled && (s.abliteration.len > 0 || s.cvecs.len > 0)
}

pub fn (mut s SteeringRuntime) apply_layer(layer_idx int, mut x []f32) !int {
	if !s.enabled {
		return 0
	}
	mut applied := 0
	for ab in s.abliteration {
		if ab.layer_idx == layer_idx {
			apply_dual_abliteration(mut x, ab)!
			applied++
			s.applied_ops++
		}
	}
	for cv in s.cvecs {
		if cv.layer_idx == layer_idx {
			apply_control_vector(mut x, cv)!
			applied++
			s.applied_ops++
		}
	}
	return applied
}
