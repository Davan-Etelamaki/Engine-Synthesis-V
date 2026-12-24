// Scope: Analytical oracle tests for damped Levenberg-Marquardt 2D layout constraint solver.
// Targets: solve_layout_lm, layout_jacobian_rank, resolve_workflow_zone_layout.
// Invariants: converges to < 1e-3 residual on valid layouts, computes exact Jacobian-rank DOF,
//             flags overconstrained conflicting constraint indices, leaves boxes untouched on conflict.
module diffusion

import math

fn test_lm_layout_solver_converges_and_reports_exact_dof() {
	// Two free boxes on a 1000x500 canvas with 8 free variables total.
	// Apply 8 independent constraints:
	//   box0: margin_left=50, margin_top=40, fixed_width=300, aspect_ratio=1.5 (h=200)
	//   box1: h_spacing(box0, box1)=20 (x1=370), align_top(box0, box1) (y1=40),
	//         equal_height(box0, box1) (h1=200), margin_right=50 (w1=1000-50-370=580)
	boxes := [
		LayoutBox{ id: 'hero', x: 10.0, y: 10.0, w: 100.0, h: 100.0 },
		LayoutBox{ id: 'sidebar', x: 200.0, y: 200.0, w: 100.0, h: 100.0 },
	]
	constraints := [
		LayoutConstraint{ kind: .margin_left, a: 0, target: 50.0 },
		LayoutConstraint{ kind: .margin_top, a: 0, target: 40.0 },
		LayoutConstraint{ kind: .fixed_width, a: 0, target: 300.0 },
		LayoutConstraint{ kind: .aspect_ratio, a: 0, target: 1.5 },
		LayoutConstraint{ kind: .h_spacing, a: 0, b: 1, target: 20.0 },
		LayoutConstraint{ kind: .align_top, a: 0, b: 1 },
		LayoutConstraint{ kind: .equal_height, a: 0, b: 1 },
		LayoutConstraint{ kind: .margin_right, a: 1, target: 50.0 },
	]

	res := resolve_workflow_zone_layout(boxes, constraints, 1000.0, 500.0) or { panic(err) }
	assert res.converged, 'expected convergence, max_residual=${res.max_residual}'
	assert res.max_residual < 1.0e-3
	assert res.conflicting_constraints.len == 0
	assert res.free_vars == 8
	assert res.jacobian_rank == 8
	assert res.remaining_dof == 0

	b0 := res.boxes[0]
	b1 := res.boxes[1]
	assert math.abs(b0.x - 50.0) < 1.0e-3
	assert math.abs(b0.y - 40.0) < 1.0e-3
	assert math.abs(b0.w - 300.0) < 1.0e-3
	assert math.abs(b0.h - 200.0) < 1.0e-3
	assert math.abs(b1.x - 370.0) < 1.0e-3
	assert math.abs(b1.y - 40.0) < 1.0e-3
	assert math.abs(b1.w - 580.0) < 1.0e-3
	assert math.abs(b1.h - 200.0) < 1.0e-3
}

fn test_lm_layout_solver_underconstrained_dof_analysis() {
	boxes := [
		LayoutBox{ id: 'card', x: 10.0, y: 20.0, w: 80.0, h: 40.0 },
	]
	constraints := [
		LayoutConstraint{ kind: .margin_left, a: 0, target: 30.0 },
		LayoutConstraint{ kind: .fixed_width, a: 0, target: 120.0 },
	]
	res := solve_layout_lm(boxes, constraints, 800.0, 600.0, 32) or { panic(err) }
	assert res.converged
	assert res.free_vars == 4
	assert res.jacobian_rank == 2
	assert res.remaining_dof == 2
	assert math.abs(res.boxes[0].x - 30.0) < 1.0e-4
	assert math.abs(res.boxes[0].w - 120.0) < 1.0e-4
}

fn test_lm_layout_solver_flags_overconstrained_conflict_and_preserves_original_boxes() {
	orig := [
		LayoutBox{ id: 'panel', x: 15.0, y: 25.0, w: 150.0, h: 75.0 },
	]
	// Conflicting constraints: fixed_width == 100 AND fixed_width == 260 on box 0!
	constraints := [
		LayoutConstraint{ kind: .margin_left, a: 0, target: 20.0 },
		LayoutConstraint{ kind: .fixed_width, a: 0, target: 100.0 },
		LayoutConstraint{ kind: .fixed_width, a: 0, target: 260.0 },
	]
	res := solve_layout_lm(orig, constraints, 800.0, 600.0, 64) or { panic(err) }
	assert !res.converged, 'expected conflict failure'
	assert res.max_residual > 10.0
	assert 1 in res.conflicting_constraints
	assert 2 in res.conflicting_constraints
	// Transactional guarantee: original boxes are untouched on conflict
	assert res.boxes[0].x == orig[0].x
	assert res.boxes[0].y == orig[0].y
	assert res.boxes[0].w == orig[0].w
	assert res.boxes[0].h == orig[0].h
}

fn test_lm_layout_solver_rejects_nonfinite_canvas_and_boxes() {
	ok_box := [LayoutBox{ id: 'a', x: 10.0, y: 10.0, w: 50.0, h: 50.0 }]
	for bad_cw in [math.inf(1), math.inf(-1), math.nan()] {
		mut failed := false
		_ = solve_layout_lm(ok_box, [], bad_cw, 500.0, 16) or {
			failed = true
			LayoutSolveResult{}
		}
		assert failed, 'expected reject for canvas_w=${bad_cw}'
	}
	mut failed_ch := false
	_ = solve_layout_lm(ok_box, [], 500.0, math.inf(1), 16) or {
		failed_ch = true
		LayoutSolveResult{}
	}
	assert failed_ch

	bad_boxes := [
		LayoutBox{ id: 'nan_x', x: math.nan(), y: 0.0, w: 10.0, h: 10.0 },
		LayoutBox{ id: 'inf_y', x: 0.0, y: math.inf(1), w: 10.0, h: 10.0 },
		LayoutBox{ id: 'nan_w', x: 0.0, y: 0.0, w: math.nan(), h: 10.0 },
		LayoutBox{ id: 'inf_h', x: 0.0, y: 0.0, w: 10.0, h: math.inf(-1) },
	]
	for bb in bad_boxes {
		mut failed := false
		_ = solve_layout_lm([bb], [], 500.0, 500.0, 16) or {
			failed = true
			LayoutSolveResult{}
		}
		assert failed, 'expected reject for non-finite box ${bb.id}'
	}
}

fn test_layout_jacobian_rank_direct() {
	// 2x2 identity -> rank 2
	assert layout_jacobian_rank([1.0, 0.0, 0.0, 1.0], 2, 2, 1.0e-7) == 2
	// 2x3 rank-1 (second row is 2x first row) -> rank 1
	assert layout_jacobian_rank([1.0, 2.0, 3.0, 2.0, 4.0, 6.0], 2, 3, 1.0e-7) == 1
	// Zero matrix -> rank 0
	assert layout_jacobian_rank([0.0, 0.0, 0.0, 0.0], 2, 2, 1.0e-7) == 0
}
