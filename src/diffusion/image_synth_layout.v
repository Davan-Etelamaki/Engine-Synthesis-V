module diffusion

import math

// Damped Levenberg-Marquardt 2D layout constraint solver with central-difference
// Jacobian, column-pivoted Jacobian-rank DOF analysis, and transactional conflict
// isolation (original layer geometry is preserved untouched when overconstrained).

pub struct LayoutBox {
pub mut:
	id    string
	x     f64
	y     f64
	w     f64
	h     f64
	fixed bool
}

pub enum LayoutConstraintKind {
	align_left
	align_right
	align_top
	align_bottom
	align_center_x
	align_center_y
	h_spacing
	v_spacing
	aspect_ratio
	fixed_width
	fixed_height
	margin_left
	margin_top
	margin_right
	margin_bottom
	equal_width
	equal_height
}

pub struct LayoutConstraint {
pub:
	kind   LayoutConstraintKind
	a      int
	b      int = -1
	target f64
}

pub struct LayoutSolveResult {
pub:
	boxes                   []LayoutBox
	converged               bool
	iterations              int
	max_residual            f64
	free_vars               int
	jacobian_rank           int
	remaining_dof           int
	conflicting_constraints []int
}

fn eval_layout_residual(boxes []LayoutBox, c LayoutConstraint, canvas_w f64, canvas_h f64) f64 {
	ba := boxes[c.a]
	return match c.kind {
		.align_left {
			ba.x - boxes[c.b].x
		}
		.align_right {
			(ba.x + ba.w) - (boxes[c.b].x + boxes[c.b].w)
		}
		.align_top {
			ba.y - boxes[c.b].y
		}
		.align_bottom {
			(ba.y + ba.h) - (boxes[c.b].y + boxes[c.b].h)
		}
		.align_center_x {
			(ba.x + 0.5 * ba.w) - (boxes[c.b].x + 0.5 * boxes[c.b].w)
		}
		.align_center_y {
			(ba.y + 0.5 * ba.h) - (boxes[c.b].y + 0.5 * boxes[c.b].h)
		}
		.h_spacing {
			boxes[c.b].x - (ba.x + ba.w) - c.target
		}
		.v_spacing {
			boxes[c.b].y - (ba.y + ba.h) - c.target
		}
		.aspect_ratio {
			ba.w - c.target * ba.h
		}
		.fixed_width {
			ba.w - c.target
		}
		.fixed_height {
			ba.h - c.target
		}
		.margin_left {
			ba.x - c.target
		}
		.margin_top {
			ba.y - c.target
		}
		.margin_right {
			(canvas_w - (ba.x + ba.w)) - c.target
		}
		.margin_bottom {
			(canvas_h - (ba.y + ba.h)) - c.target
		}
		.equal_width {
			ba.w - boxes[c.b].w
		}
		.equal_height {
			ba.h - boxes[c.b].h
		}
	}
}

fn constraint_needs_b(kind LayoutConstraintKind) bool {
	return kind in [.align_left, .align_right, .align_top, .align_bottom, .align_center_x,
		.align_center_y, .h_spacing, .v_spacing, .equal_width, .equal_height]
}

fn unpack_vars_to_boxes(base []LayoutBox, vars []f64, var_map []int) []LayoutBox {
	mut out := base.clone()
	for i in 0 .. out.len {
		base_v := var_map[i]
		if base_v >= 0 {
			out[i].x = vars[base_v]
			out[i].y = vars[base_v + 1]
			out[i].w = vars[base_v + 2]
			out[i].h = vars[base_v + 3]
		}
	}
	return out
}

fn eval_residuals_vec(base []LayoutBox, vars []f64, var_map []int, constraints []LayoutConstraint, canvas_w f64, canvas_h f64) []f64 {
	boxes := unpack_vars_to_boxes(base, vars, var_map)
	mut r := []f64{len: constraints.len}
	for i, c in constraints {
		r[i] = eval_layout_residual(boxes, c, canvas_w, canvas_h)
	}
	return r
}

fn compute_central_diff_jacobian(base []LayoutBox, vars []f64, var_map []int, constraints []LayoutConstraint, canvas_w f64, canvas_h f64) []f64 {
	m := constraints.len
	n := vars.len
	mut jac := []f64{len: m * n}
	if m == 0 || n == 0 {
		return jac
	}
	eps := 1.0e-6
	inv_2eps := 0.5 / eps
	mut perturbed := vars.clone()
	for j in 0 .. n {
		orig := vars[j]
		perturbed[j] = orig + eps
		r_plus := eval_residuals_vec(base, perturbed, var_map, constraints, canvas_w, canvas_h)
		perturbed[j] = orig - eps
		r_minus := eval_residuals_vec(base, perturbed, var_map, constraints, canvas_w, canvas_h)
		perturbed[j] = orig
		for i in 0 .. m {
			jac[i * n + j] = (r_plus[i] - r_minus[i]) * inv_2eps
		}
	}
	return jac
}

// solve_linear_system_pivoted solves A * x = b (n x n) using Gaussian elimination with
// partial pivoting. Returns none if singular.
fn solve_linear_system_pivoted(a_in []f64, b_in []f64, n int) ?[]f64 {
	mut a := a_in.clone()
	mut b := b_in.clone()
	for col in 0 .. n {
		mut pivot_row := col
		mut pivot_abs := math.abs(a[col * n + col])
		for row in col + 1 .. n {
			v := math.abs(a[row * n + col])
			if v > pivot_abs {
				pivot_abs = v
				pivot_row = row
			}
		}
		if pivot_abs < 1.0e-14 {
			return none
		}
		if pivot_row != col {
			for k in col .. n {
				tmp := a[col * n + k]
				a[col * n + k] = a[pivot_row * n + k]
				a[pivot_row * n + k] = tmp
			}
			tmp_b := b[col]
			b[col] = b[pivot_row]
			b[pivot_row] = tmp_b
		}
		diag := a[col * n + col]
		for row in col + 1 .. n {
			factor := a[row * n + col] / diag
			a[row * n + col] = 0.0
			for k in col + 1 .. n {
				a[row * n + k] -= factor * a[col * n + k]
			}
			b[row] -= factor * b[col]
		}
	}
	mut x := []f64{len: n}
	for row := n - 1; row >= 0; row-- {
		mut sum := b[row]
		for k in row + 1 .. n {
			sum -= a[row * n + k] * x[k]
		}
		x[row] = sum / a[row * n + row]
	}
	return x
}

// layout_jacobian_rank computes the numerical rank of an m x n Jacobian matrix using
// full-pivoting (row + column) Gaussian elimination.
pub fn layout_jacobian_rank(jac []f64, m int, n int, tol f64) int {
	if m <= 0 || n <= 0 || jac.len < m * n {
		return 0
	}
	mut mat := jac[..m * n].clone()
	mut rank := 0
	min_dim := if m < n { m } else { n }
	for step in 0 .. min_dim {
		mut best_r := step
		mut best_c := step
		mut best_val := 0.0
		for r in step .. m {
			for c in step .. n {
				v := math.abs(mat[r * n + c])
				if v > best_val {
					best_val = v
					best_r = r
					best_c = c
				}
			}
		}
		if best_val <= tol {
			break
		}
		if best_r != step {
			for c in step .. n {
				tmp := mat[step * n + c]
				mat[step * n + c] = mat[best_r * n + c]
				mat[best_r * n + c] = tmp
			}
		}
		if best_c != step {
			for r in 0 .. m {
				tmp := mat[r * n + step]
				mat[r * n + step] = mat[r * n + best_c]
				mat[r * n + best_c] = tmp
			}
		}
		pivot := mat[step * n + step]
		for r in step + 1 .. m {
			factor := mat[r * n + step] / pivot
			mat[r * n + step] = 0.0
			for c in step + 1 .. n {
				mat[r * n + c] -= factor * mat[step * n + c]
			}
		}
		rank++
	}
	return rank
}

// solve_layout_lm solves 2D multi-layer layout constraints using damped Levenberg-Marquardt
// with Marquardt diagonal scaling (J^T J + lambda*(I + diag(J^T J))) dx = -J^T r,
// Jacobian-rank DOF analysis, and transactional conflict isolation.
pub fn solve_layout_lm(boxes []LayoutBox, constraints []LayoutConstraint, canvas_w f64, canvas_h f64, max_iters int) !LayoutSolveResult {
	if canvas_w <= 0.0 || canvas_h <= 0.0 || math.is_nan(canvas_w) || math.is_nan(canvas_h)
		|| math.is_inf(canvas_w, 0) || math.is_inf(canvas_h, 0) {
		return error('canvas dimensions must be finite and positive, got ${canvas_w}x${canvas_h}')
	}
	if max_iters < 1 || max_iters > 500 {
		return error('max_iters must be in [1, 500], got ${max_iters}')
	}
	for idx, b in boxes {
		if math.is_nan(b.x) || math.is_inf(b.x, 0) || math.is_nan(b.y) || math.is_inf(b.y, 0)
			|| math.is_nan(b.w) || math.is_inf(b.w, 0) || math.is_nan(b.h) || math.is_inf(b.h, 0) {
			return error('boxes[${idx}] coordinates/dimensions must be finite')
		}
	}
	for idx, c in constraints {
		if c.a < 0 || c.a >= boxes.len {
			return error('constraint[${idx}].a=${c.a} out of bounds [0, ${boxes.len})')
		}
		if constraint_needs_b(c.kind) && (c.b < 0 || c.b >= boxes.len) {
			return error('constraint[${idx}].b=${c.b} out of bounds [0, ${boxes.len})')
		}
		if math.is_nan(c.target) || math.is_inf(c.target, 0) {
			return error('constraint[${idx}].target must be finite')
		}
	}

	mut var_map := []int{len: boxes.len, init: -1}
	mut vars := []f64{cap: boxes.len * 4}
	for i, b in boxes {
		if !b.fixed {
			var_map[i] = vars.len
			vars << b.x
			vars << b.y
			vars << b.w
			vars << b.h
		}
	}
	n := vars.len
	m := constraints.len
	tol := 1.0e-6
	conflict_tol := 1.0e-3

	mut r := eval_residuals_vec(boxes, vars, var_map, constraints, canvas_w, canvas_h)
	mut cost := 0.0
	mut max_res := 0.0
	for rv in r {
		cost += 0.5 * rv * rv
		av := math.abs(rv)
		if av > max_res {
			max_res = av
		}
	}

	mut lambda := 1.0e-3
	mut iters := 0
	if n > 0 && m > 0 {
		mut jtj := []f64{len: n * n}
		mut rhs := []f64{len: n}
		mut a := []f64{len: n * n}
		mut trial_vars := []f64{len: n}
		for iter in 0 .. max_iters {
			if max_res < tol {
				break
			}
			iters = iter + 1
			jac := compute_central_diff_jacobian(boxes, vars, var_map, constraints, canvas_w,
				canvas_h)

			// Build J^T J and -J^T r
			for j in 0 .. n {
				mut g_j := 0.0
				for i in 0 .. m {
					g_j -= jac[i * n + j] * r[i]
				}
				rhs[j] = g_j
				for k in j .. n {
					mut acc := 0.0
					for i in 0 .. m {
						acc += jac[i * n + j] * jac[i * n + k]
					}
					jtj[j * n + k] = acc
					jtj[k * n + j] = acc
				}
			}

			mut accepted := false
			mut step_norm := 0.0
			for _ in 0 .. 12 {
				for idx := 0; idx < n * n; idx++ {
					a[idx] = jtj[idx]
				}
				for j in 0 .. n {
					diag := a[j * n + j]
					a[j * n + j] = diag + lambda * (1.0 + diag)
				}
				dx := solve_linear_system_pivoted(a, rhs, n) or {
					lambda = math.min(lambda * 10.0, 1.0e9)
					continue
				}
				step_norm = 0.0
				for j in 0 .. n {
					trial_vars[j] = vars[j] + dx[j]
					step_norm += dx[j] * dx[j]
				}
				step_norm = math.sqrt(step_norm)
				mut trial_r := eval_residuals_vec(boxes, trial_vars, var_map, constraints,
					canvas_w, canvas_h)
				mut trial_cost := 0.0
				mut trial_max := 0.0
				for rv in trial_r {
					trial_cost += 0.5 * rv * rv
					av := math.abs(rv)
					if av > trial_max {
						trial_max = av
					}
				}
				if trial_cost < cost {
					for j in 0 .. n {
						vars[j] = trial_vars[j]
					}
					for i in 0 .. r.len {
						r[i] = trial_r[i]
					}
					cost = trial_cost
					max_res = trial_max
					lambda = math.max(lambda * 0.3, 1.0e-9)
					accepted = true
					break
				}
				lambda = math.min(lambda * 5.0, 1.0e9)
			}
			if !accepted || step_norm < 1.0e-9 {
				break
			}
		}
	}

	final_jac := compute_central_diff_jacobian(boxes, vars, var_map, constraints, canvas_w,
		canvas_h)
	rank := layout_jacobian_rank(final_jac, m, n, 1.0e-7)
	remaining_dof := if n >= rank { n - rank } else { 0 }

	mut conflicts := []int{}
	for i, rv in r {
		if math.abs(rv) > conflict_tol {
			conflicts << i
		}
	}
	converged := max_res <= conflict_tol && conflicts.len == 0
	// Transactional guarantee: leave original boxes untouched on conflict.
	out_boxes := if converged {
		unpack_vars_to_boxes(boxes, vars, var_map)
	} else {
		boxes.clone()
	}

	return LayoutSolveResult{
		boxes:                   out_boxes
		converged:               converged
		iterations:              iters
		max_residual:            max_res
		free_vars:               n
		jacobian_rank:           rank
		remaining_dof:           remaining_dof
		conflicting_constraints: conflicts
	}
}
