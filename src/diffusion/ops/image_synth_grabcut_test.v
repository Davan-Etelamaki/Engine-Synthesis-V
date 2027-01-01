// Scope: Analytical and directional oracle tests for max-flow GrabCut and fast JBU upsampling.
// Targets: GraphCutSolver, grabcut_select_subject, grabcut_select_sky, grabcut_refine_mask, joint_bilateral_upsample_mask.
// Invariants: exact min-cut value on analytical graph, accurate fg/bg and sky/ground separation,
// sharp edge alignment in JBU, and live wiring through sel.subject and comp.refine_mask.
module ops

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

fn test_graph_cut_t_weights_and_orphan_adoption() {
	// Adding both source and sink weights on the same node pushes min(cs, ct) immediately into flow.
	mut g_tw := new_graph_cut_solver(2, 2)
	g_tw.add_t_weights(0, 7.0, 2.0)
	g_tw.add_t_weights(0, 1.0, 9.0)
	// First call: flow=2, tr=+5. Second call: cs=6, ct=9 -> flow+=6 (=8), tr=-3.
	f_tw := g_tw.maxflow()
	assert math.abs(f_tw - 8.0) < 1e-9
	assert !g_tw.in_source(0)

	// 6-node network with competing source/sink trees and saturated parent links to exercise orphan adoption.
	// Source terminals: 0 (cap 10), 1 (cap 4). Sink terminals: 4 (cap 5), 5 (cap 9).
	// Edges: 0->2 (3), 0->3 (7), 1->2 (6), 2->4 (5), 2->3 (2), 3->4 (4), 3->5 (8).
	// Unique min-cut puts {0,1,2,3,4} on S side and {5} on T side: 4->T (5) + 3->5 (8) = 13.
	mut g := new_graph_cut_solver(6, 12)
	g.add_t_weights(0, 10.0, 0.0)
	g.add_t_weights(1, 4.0, 0.0)
	g.add_t_weights(4, 0.0, 5.0)
	g.add_t_weights(5, 0.0, 9.0)
	g.add_edge(0, 2, 3.0, 0.0)
	g.add_edge(0, 3, 7.0, 0.0)
	g.add_edge(1, 2, 6.0, 0.0)
	g.add_edge(2, 4, 5.0, 0.0)
	g.add_edge(2, 3, 2.0, 0.0)
	g.add_edge(3, 4, 4.0, 0.0)
	g.add_edge(3, 5, 8.0, 0.0)
	flow := g.maxflow()
	assert math.abs(flow - 13.0) < 1e-6, 'expected exact maxflow 13.0, got ${flow}'
	assert g.in_source(0) || g.in_source(1)
	assert g.in_source(2) && g.in_source(3) && g.in_source(4)
	assert !g.in_source(5)
}

fn test_gc_helpers_lab_gmm_nll_otsu_components_and_jbu_axis() {
	// sRGB-to-linear and Lab transfer thresholds.
	assert math.abs(gc_srgb_to_lin(5.0) - (5.0 / 255.0) / 12.92) < 1e-9
	assert gc_srgb_to_lin(255.0) == 1.0
	assert math.abs(gc_lab_f(0.001) - (7.787 * 0.001 + 16.0 / 116.0)) < 1e-9
	assert math.abs(gc_lab_f(1.0) - 1.0) < 1e-9

	// gc_shrink_to_lab handles 1x1 and preserves aspect ratio when downscaling.
	one := [u8(200), 100, 50, 255]
	s1 := gc_shrink_to_lab(one, 1, 1, 64)
	assert s1.w == 1 && s1.h == 1 && s1.rgb.len == 3 && s1.lab.len == 3
	big_w := 160
	big_h := 80
	big_rgba := []u8{len: big_w * big_h * 4, init: 120}
	s_big := gc_shrink_to_lab(big_rgba, big_w, big_h, 64)
	assert s_big.w == 64 && s_big.h == 32

	// gc_fit_lab_gmm: empty idx fallback, k > n clamp, and constant variance floor (>= 9).
	empty_gmm := gc_fit_lab_gmm([]f32{}, []int{}, 5)
	assert empty_gmm.k == 1 && empty_gmm.c[0] == 10.0

	const_lab := [f32(50.0), 10.0, -20.0, 50.0, 10.0, -20.0]
	gmm := gc_fit_lab_gmm(const_lab, [0, 1], 5)
	assert gmm.k == 2
	assert gmm.iv[0] <= (1.0 / 9.0) + 1e-12
	assert gc_nll(&gmm, const_lab, 0, true) == 0.0
	nll_full := gc_nll(&gmm, const_lab, 0, false)
	assert math.abs(nll_full - math.min(gmm.c[0], gmm.c[1])) < 1e-9

	// gc_otsu_threshold: empty, constant, and bimodal split.
	assert gc_otsu_threshold([]f32{}) == 0.0
	c_thr := gc_otsu_threshold([f32(1.0), 1.0, 1.0, 1.0])
	assert !math.is_nan(c_thr) && c_thr >= 0.0
	bimodal := [f32(0.1), 0.1, 0.12, 0.08, 0.9, 0.88, 0.92, 0.9]
	b_thr := gc_otsu_threshold(bimodal)
	assert b_thr > 0.12 && b_thr < 0.88
	mut low_cnt := 0
	mut high_cnt := 0
	for v in bimodal {
		if f64(v) < b_thr {
			low_cnt++
		} else {
			high_cnt++
		}
	}
	assert low_cnt == 4 && high_cnt == 4

	// gc_clean_mask removes tiny FG speckle, fills enclosed BG hole when <= max_hole, keeps border BG.
	mut m := []u8{len: 7 * 7}
	for y := 1; y < 6; y++ {
		for x := 1; x < 6; x++ {
			m[y * 7 + x] = 1
		}
	}
	// Single-pixel enclosed BG hole at (3, 3) and disconnected 1-pixel FG speckle at (0, 0).
	m[3 * 7 + 3] = 0
	m[0] = 1
	// With max_hole=0, enclosed hole stays 0 while speckle at (0, 0) is removed.
	gc_clean_mask(mut m, 7, 7, 0.1, 0)
	assert m[0] == 0
	assert m[3 * 7 + 3] == 0
	assert m[6] == 0
	// With max_hole=2, enclosed hole is filled to 1 while border BG stays 0.
	gc_clean_mask(mut m, 7, 7, 0.1, 2)
	assert m[3 * 7 + 3] == 1
	assert m[6] == 0

	// All-FG mask hits bg_sizes.len == 0 early return without error.
	mut all_fg := []u8{len: 9, init: 1}
	gc_clean_mask(mut all_fg, 3, 3, 0.1, -1)
	assert all_fg[4] == 1

	// jbu_build_axis bounds and peak weight centering.
	ax := jbu_build_axis(16, 4, 2)
	assert ax.idx.len == 16 * 5 && ax.wt.len == 16 * 5 && ax.centre.len == 16
	for i in ax.idx {
		assert i >= 0 && i < 4
	}
	for wv in ax.wt {
		assert wv > 0.0 && wv <= 1.0
	}
}

fn test_jbu_soft_mask_validation_and_grabcut_edge_guards() {
	// Invalid inputs rejected by all 4 public entrypoints.
	rgba4 := []u8{len: 4 * 4 * 4}
	lo_rgb := []f32{len: 2 * 2 * 3}
	lo_m := []u8{len: 2 * 2}
	if _ := joint_bilateral_upsample_mask(rgba4, 0, 4, lo_rgb, lo_m, 2, 2) {
		assert false
	}
	if _ := joint_bilateral_upsample_mask(rgba4, 4, 4, lo_rgb, []u8{len: 1}, 2, 2) {
		assert false
	}
	if _ := joint_bilateral_upsample_mask([]u8{len: 4}, 4, 4, lo_rgb, lo_m, 2, 2) {
		assert false
	}
	if _ := grabcut_select_subject([]u8{len: 8}, 4, 4) {
		assert false
	}
	if _ := grabcut_select_subject(rgba4, 0, 4) {
		assert false
	}
	if _ := grabcut_select_sky([]u8{len: 8}, 4, 4) {
		assert false
	}
	if _ := grabcut_select_sky(rgba4, 4, 0) {
		assert false
	}
	if _ := grabcut_refine_mask(rgba4, []u8{len: 1}, 4, 4, 2) {
		assert false
	}
	if _ := grabcut_refine_mask(rgba4, []u8{len: 16}, 0, 4, 2) {
		assert false
	}
	// 32-bit int overflow guard: 65536*16384*4 wraps to 0 mod 2^32 in signed/unsigned 32-bit int.
	if _ := joint_bilateral_upsample_mask([]u8{}, 65536, 16384, lo_rgb, lo_m, 2, 2) {
		assert false, 'JBU hi dims i32 wrap must fail'
	}
	if _ := joint_bilateral_upsample_mask(rgba4, 4, 4, []f32{}, []u8{}, 65536, 65536) {
		assert false, 'JBU lo dims i32 wrap must fail'
	}
	if _ := grabcut_select_subject([]u8{}, 65536, 16384) {
		assert false, 'grabcut_select_subject i32 wrap must fail'
	}
	if _ := grabcut_select_sky([]u8{}, 65536, 16384) {
		assert false, 'grabcut_select_sky i32 wrap must fail'
	}
	if _ := grabcut_refine_mask([]u8{}, []u8{}, 65536, 16384, 2) {
		assert false, 'grabcut_refine_mask i32 wrap must fail'
	}

	// Soft (non-binary) mask exercises non-uniform JBU branch and monotonic smoothstep transition.
	w := 16
	h := 16
	guide := []u8{len: w * h * 4, init: 128}
	soft_rgb := []f32{len: 4 * 4 * 3, init: 128.0}
	mut soft_lo := []u8{len: 4 * 4}
	for y := 0; y < 4; y++ {
		soft_lo[y * 4] = 0
		soft_lo[y * 4 + 1] = 102
		soft_lo[y * 4 + 2] = 153
		soft_lo[y * 4 + 3] = 255
	}
	soft_up := joint_bilateral_upsample_mask(guide, w, h, soft_rgb, soft_lo, 4, 4) or {
		panic(err)
	}
	assert soft_up.len == w * h
	assert soft_up[8 * w + 0] < soft_up[8 * w + 8]
	assert soft_up[8 * w + 8] < soft_up[8 * w + 15]

	// Uniform solid image hits grabcut_select_subject fallback init box (< 0.5% Otsu candidates).
	solid := []u8{len: 24 * 24 * 4, init: 128}
	subj_flat := grabcut_select_subject(solid, 24, 24) or { panic(err) }
	assert subj_flat.len == 24 * 24

	// Dark top image and high-texture top image return all-zero sky masks cleanly.
	dark := []u8{len: 24 * 24 * 4, init: 10}
	sky_dark := grabcut_select_sky(dark, 24, 24) or { panic(err) }
	for v in sky_dark {
		assert v == 0
	}
	mut noisy := []u8{len: 24 * 24 * 4}
	for y := 0; y < 24; y++ {
		for x := 0; x < 24; x++ {
			o := (y * 24 + x) * 4
			// 2-px blocks ensure interior central differences (xp-xm, yp-ym) stay non-zero.
			v := if (((x / 2) + (y / 2)) & 1) == 0 { u8(250) } else { u8(20) }
			noisy[o] = v
			noisy[o + 1] = v
			noisy[o + 2] = v
			noisy[o + 3] = 255
		}
	}
	sky_noisy := grabcut_select_sky(noisy, 24, 24) or { panic(err) }
	for v in sky_noisy {
		assert v == 0
	}

	// grabcut_refine_mask clamps iters to [1, 8] and exits cleanly on all-zero / all-255 masks.
	zeros := []u8{len: 24 * 24}
	ones := []u8{len: 24 * 24, init: 255}
	ref0 := grabcut_refine_mask(solid, zeros, 24, 24, 0) or { panic(err) }
	ref1 := grabcut_refine_mask(solid, ones, 24, 24, 20) or { panic(err) }
	assert ref0.len == 24 * 24 && ref1.len == 24 * 24
	for v in ref0 {
		assert v == 0
	}
	for v in ref1 {
		assert v == 255
	}
}
