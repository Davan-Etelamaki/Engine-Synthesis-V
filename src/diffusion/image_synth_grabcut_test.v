// Scope: Analytical and directional oracle tests for max-flow GrabCut and fast JBU upsampling.
// Targets: GraphCutSolver, grabcut_select_subject, grabcut_select_sky, grabcut_refine_mask, joint_bilateral_upsample_mask.
// Invariants: exact min-cut value on analytical graph, accurate fg/bg and sky/ground separation,
// sharp edge alignment in JBU, and live wiring through sel.subject and comp.refine_mask.
module diffusion

import math

fn test_graph_cut_solver_exact_analytical_min_cut() {
	// 4-node graph: S->0 (10), S->1 (5), 0->2 (4), 1->2 (6), 1->3 (3), 2->T (8), 3->T (7).
	// Paths: S->0->2->T (cap 4), S->1->2->T (cap 4 remaining at 2->T), S->1->3->T (cap 1 remaining at S->1).
	// Exact max-flow / min-cut = 4 + 4 + 1 = 9.
	mut g := new_graph_cut_solver(4, 8)
	g.add_t_weights(0, 10.0, 0.0)
	g.add_t_weights(1, 5.0, 0.0)
	g.add_t_weights(2, 0.0, 8.0)
	g.add_t_weights(3, 0.0, 7.0)
	g.add_edge(0, 2, 4.0, 0.0)
	g.add_edge(1, 2, 6.0, 0.0)
	g.add_edge(1, 3, 3.0, 0.0)
	flow := g.maxflow()
	assert math.abs(flow - 9.0) < 1e-6, 'expected exact maxflow 9.0, got ${flow}'
	// Node 0 still has residual capacity from S (10 - 4 = 6 > 0), so 0 is in source set.
	// Node 3 has residual capacity to T (7 - 1 = 6 > 0), so 3 is in sink set.
	assert g.in_source(0)
	assert !g.in_source(3)
}

fn test_grabcut_select_subject_separates_foreground_from_background() {
	w := 64
	h := 64
	mut rgba := []u8{len: w * h * 4}
	// Uniform cool blue background with vivid warm orange centered circle subject.
	cx := 32.0
	cy := 32.0
	rad := 14.0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			dx := f64(x) - cx
			dy := f64(y) - cy
			if dx * dx + dy * dy <= rad * rad {
				rgba[o] = 240
				rgba[o + 1] = 110
				rgba[o + 2] = 25
				rgba[o + 3] = 255
			} else {
				rgba[o] = 20
				rgba[o + 1] = 70
				rgba[o + 2] = 180
				rgba[o + 3] = 255
			}
		}
	}
	mask := grabcut_select_subject(rgba, w, h) or { panic(err) }
	assert mask.len == w * h
	// Compute IoU against exact ground-truth circle.
	mut inter := 0
	mut uni := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dx := f64(x) - cx
			dy := f64(y) - cy
			gt_fg := dx * dx + dy * dy <= rad * rad
			pred_fg := mask[y * w + x] >= 128
			if gt_fg && pred_fg {
				inter++
			}
			if gt_fg || pred_fg {
				uni++
			}
		}
	}
	iou := f64(inter) / f64(uni)
	assert iou > 0.85, 'expected GrabCut subject IoU > 0.85, got ${iou}'
	assert mask[32 * w + 32] >= 200
	assert mask[2 * w + 2] <= 55

	// Live wiring through execute_image_ops_batch('sel.subject', mode: 'grabcut').
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   rgba
		width:  w
		height: h
		ops:    [ImageOpItem{ op: 'sel.subject', mode: 'grabcut' }]
	})
	assert res.ok, res.error_reason
	assert res.selection == mask
}

fn test_grabcut_select_sky_and_jbu_edge_alignment() {
	w := 64
	h := 64
	mut rgba := []u8{len: w * h * 4}
	// Smooth bright blue sky in top half, textured dark green/brown ground in bottom half.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			if y < 28 {
				rgba[o] = 135
				rgba[o + 1] = 195
				rgba[o + 2] = 245
				rgba[o + 3] = 255
			} else {
				tex := if ((x + y) % 2) == 0 { 25 } else { 0 }
				rgba[o] = u8(45 + tex)
				rgba[o + 1] = u8(65 + tex)
				rgba[o + 2] = u8(30 + tex)
				rgba[o + 3] = 255
			}
		}
	}
	sky := grabcut_select_sky(rgba, w, h) or { panic(err) }
	assert sky.len == w * h
	// Top sky rows must be selected; bottom ground rows must be rejected.
	assert sky[8 * w + 32] >= 200
	assert sky[52 * w + 32] <= 55

	// Direct JBU test: 16x16 low-res mask upsampled to 64x64 guided by sharp vertical step at x=32.
	mut step_rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			if x < 32 {
				step_rgba[o], step_rgba[o + 1], step_rgba[o + 2], step_rgba[o + 3] = 230, 30, 30, 255
			} else {
				step_rgba[o], step_rgba[o + 1], step_rgba[o + 2], step_rgba[o + 3] = 20, 20, 220, 255
			}
		}
	}
	s := gc_shrink_to_lab(step_rgba, w, h, 16)
	mut lo_m := []u8{len: s.w * s.h}
	for y := 0; y < s.h; y++ {
		for x := 0; x < s.w; x++ {
			if x < s.w / 2 {
				lo_m[y * s.w + x] = 1
			}
		}
	}
	up := joint_bilateral_upsample_mask(step_rgba, w, h, s.rgb, lo_m, s.w, s.h) or { panic(err) }
	// Uniform interiors must be exact 255 / 0; pixels immediately across sharp guide edge must align.
	assert up[32 * w + 4] == 255
	assert up[32 * w + 60] == 0
	assert up[32 * w + 30] >= 200
	assert up[32 * w + 33] <= 55

	// Direct unit test for grabcut_refine_mask + live wiring via comp.refine_mask mode='grabcut'.
	mut coarse := []u8{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < 36; x++ {
			coarse[y * w + x] = 255
		}
	}
	direct_ref := grabcut_refine_mask(step_rgba, coarse, w, h, 3) or { panic(err) }
	assert direct_ref[32 * w + 10] >= 200
	assert direct_ref[32 * w + 50] <= 55
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      step_rgba
		width:     w
		height:    h
		selection: coarse
		ops:       [ImageOpItem{ op: 'comp.refine_mask', mode: 'grabcut' }]
	})
	assert res.ok, res.error_reason
	assert res.selection == direct_ref
}

fn test_grabcut_select_sky_handles_1px_height_without_oob() {
	w := 16
	h := 1
	mut rgba := []u8{len: w * h * 4}
	for x := 0; x < w; x++ {
		o := x * 4
		rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3] = 140, 200, 250, 255
	}
	sky := grabcut_select_sky(rgba, w, h) or { panic(err) }
	assert sky.len == w * h
}
