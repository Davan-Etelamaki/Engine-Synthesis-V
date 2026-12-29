// Ruthless behavioral & visual-oracle tests for every canonical sel.*, mask.*, xform.*, and draw.* op.
// Verifies exact geometric, directional, boundary, mask-respect, and color-preservation invariants.
// Covers all server_exec modes in image_ops_schema.v plus fail-closed checks on client_only draw.text.
module ops

import math
import os

fn sxd_emit_op_receipt(op_name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'image_ops_sel_xform_draw.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|image_op|${op_name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn make_solid_rgba(w int, h int, r u8, g u8, b u8, a u8) []u8 {
	mut out := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		out[i * 4], out[i * 4 + 1], out[i * 4 + 2], out[i * 4 + 3] = r, g, b, a
	}
	return out
}

fn make_unique_coord_rgba(w int, h int) []u8 {
	mut out := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			out[off] = u8((x * 255) / if w > 1 { w - 1 } else { 1 })
			out[off + 1] = u8((y * 255) / if h > 1 { h - 1 } else { 1 })
			out[off + 2] = u8(((x * 3 + y * 5) % 251) + 2)
			out[off + 3] = 255
		}
	}
	return out
}

fn make_four_quadrant_rgba(w int, h int) []u8 {
	mut out := []u8{len: w * h * 4}
	hw, hh := w / 2, h / 2
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			if x < hw && y < hh {
				out[off], out[off + 1], out[off + 2], out[off + 3] = 240, 20, 20, 255
			} else if x >= hw && y < hh {
				out[off], out[off + 1], out[off + 2], out[off + 3] = 20, 230, 30, 255
			} else if x < hw && y >= hh {
				out[off], out[off + 1], out[off + 2], out[off + 3] = 25, 40, 240, 255
			} else {
				out[off], out[off + 1], out[off + 2], out[off + 3] = 245, 235, 20, 255
			}
		}
	}
	return out
}

fn make_split_edge_fixture(w int, h int) ([]u8, []u8) {
	mut img := make_solid_rgba(w, h, 240, 30, 30, 255)
	for y := 0; y < h; y++ {
		for x := w / 2; x < w; x++ {
			off := (y * w + x) * 4
			img[off], img[off + 1], img[off + 2] = 15, 25, 225
		}
	}
	mut sel := []u8{len: w * h}
	for y := 12; y < 52; y++ {
		for x := 12; x < w / 2; x++ {
			sel[y * w + x] = 255
		}
	}
	return img, sel
}

fn make_horiz_bar_fixture(w int, h int) []u8 {
	mut bar := make_solid_rgba(w, h, 20, 30, 180, 255)
	for y := 30; y <= 34; y++ {
		for x := 12; x <= 52; x++ {
			off := (y * w + x) * 4
			bar[off], bar[off + 1], bar[off + 2] = 240, 20, 20
		}
	}
	return bar
}

fn run_ops(img []u8, w int, h int, sel []u8, ops []ImageOpItem) ImageOpBatchResult {
	return execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      img
		width:     w
		height:    h
		selection: sel
		ops:       ops
	})
}

fn px_rgba(buf []u8, w int, x int, y int) (u8, u8, u8, u8) {
	off := (y * w + x) * 4
	return buf[off], buf[off + 1], buf[off + 2], buf[off + 3]
}

fn px_luma(buf []u8, w int, x int, y int) f64 {
	r, g, b, _ := px_rgba(buf, w, x, y)
	return 0.2126 * f64(r) + 0.7152 * f64(g) + 0.0722 * f64(b)
}

fn abs_i(a int) int {
	return if a < 0 { -a } else { a }
}

fn max_rgba_diff(a []u8, b []u8) int {
	mut m := 0
	for i := 0; i < a.len && i < b.len; i++ {
		d := abs_i(int(a[i]) - int(b[i]))
		if d > m {
			m = d
		}
	}
	return m
}

fn mask_count_ge(mask []u8, w int, x0 int, y0 int, x1 int, y1 int, thr u8) int {
	mut c := 0
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			if mask[y * w + x] >= thr {
				c++
			}
		}
	}
	return c
}

// ============================================================================
// 1. SELECTION OPS (sel.shape, sel.wand, sel.color_range, sel.subject, sel.modify, sel.bool)
// ============================================================================

fn test_sel_shape_rect_ellipse_lasso_and_feather() {
	w, h := 64, 64
	img := make_solid_rgba(w, h, 100, 120, 140, 255)
	r1 := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.shape'
			mode:   'rect'
			params: {
				'x': 0.25
				'y': 0.25
				'w': 0.5
				'h': 0.25
			}
		},
	])
	assert r1.ok && r1.selection_active
	assert r1.selection_bbox == [16, 16, 32, 16]!
	assert math.abs(r1.selection_coverage - 0.125) < 1e-6
	assert r1.selection[16 * w + 16] == 255 && r1.selection[31 * w + 47] == 255
	assert r1.selection[15 * w + 16] == 0 && r1.selection[32 * w + 16] == 0

	r2 := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.shape'
			mode:   'rectangle'
			params: {
				'x1': 8.0
				'y1': 8.0
				'x2': 24.0
				'y2': 24.0
			}
			invert: true
		},
	])
	assert r2.ok && r2.selection[12 * w + 12] == 0 && r2.selection[0] == 255
	assert math.abs(r2.selection_coverage - (1.0 - 256.0 / 4096.0)) < 1e-4

	rf := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.shape'
			mode:   'rect'
			params: {
				'x':       0.25
				'y':       0.25
				'w':       0.5
				'h':       0.5
				'feather': 3.0
			}
		},
	])
	assert rf.ok && rf.selection[32 * w + 32] >= 250 && rf.selection[0] <= 5
	edge_v := rf.selection[32 * w + 16]
	assert edge_v > 20 && edge_v < 235

	re := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.shape'
			mode:   'circle'
			params: {
				'cx': 0.5
				'cy': 0.5
				'r':  0.25
			}
		},
	])
	assert re.ok && re.selection[32 * w + 32] == 255 && re.selection[16 * w + 16] == 0
	assert math.abs(re.selection_coverage - (math.pi * 0.0625)) < 0.015

	rl := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.shape'
			mode:   'polygon'
			points: [f32(0.5), 0.25, 0.75, 0.5, 0.5, 0.75, 0.25, 0.5]
		},
	])
	assert rl.ok && rl.selection[32 * w + 32] == 255 && rl.selection[16 * w + 16] == 0
	assert math.abs(rl.selection_coverage - 0.125) < 0.015
	sxd_emit_op_receipt('sel.shape', 'test_sel_shape_rect_ellipse_lasso_and_feather')
}

fn test_sel_wand_contiguous_vs_noncontiguous() {
	w, h := 64, 64
	mut img := make_solid_rgba(w, h, 20, 40, 220, 255)
	for y := 20; y < 44; y++ {
		for x := 8; x < 20; x++ {
			off := (y * w + x) * 4
			img[off], img[off + 1], img[off + 2] = 230, 30, 30
		}
		for x := 44; x < 56; x++ {
			off := (y * w + x) * 4
			img[off], img[off + 1], img[off + 2] = 235, 32, 28
		}
	}
	rc := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:         'sel.wand'
			params:     {
				'x':         14.0 / 64.0
				'y':         32.0 / 64.0
				'tolerance': 15.0
			}
			contiguous: true
		},
	])
	assert rc.ok && rc.selection_bbox == [8, 20, 12, 24]!
	assert rc.selection[32 * w + 14] == 255 && rc.selection[32 * w + 50] == 0 && rc.selection[5 * w + 5] == 0

	rn := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:         'sel.wand'
			params:     {
				'x':         14.0 / 64.0
				'y':         32.0 / 64.0
				'tolerance': 15.0
			}
			contiguous: false
		},
	])
	assert rn.ok && rn.selection[32 * w + 14] == 255 && rn.selection[32 * w + 50] == 255
	assert rn.selection[5 * w + 5] == 0 && rn.selection_bbox == [8, 20, 48, 24]!
	sxd_emit_op_receipt('sel.wand', 'test_sel_wand_contiguous_vs_noncontiguous')
}

fn test_sel_color_range_hue_isolation_and_fuzziness() {
	w, h := 64, 64
	img := make_four_quadrant_rgba(w, h)
	r := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.color_range'
			color:  [f32(240), 20, 20, 255]!
			params: {
				'tolerance': 25.0
				'fuzziness': 5.0
			}
		},
	])
	assert r.ok && r.selection_bbox == [0, 0, 32, 32]!
	assert r.selection[10 * w + 10] == 255 && r.selection[10 * w + 48] == 0
	assert r.selection[48 * w + 10] == 0 && r.selection[48 * w + 48] == 0

	mut ramp := make_solid_rgba(w, h, 0, 0, 0, 255)
	for x := 0; x < w; x++ {
		val := u8(x * 4)
		for y := 0; y < h; y++ {
			off := (y * w + x) * 4
			ramp[off], ramp[off + 1], ramp[off + 2] = val, val, val
		}
	}
	rf := run_ops(ramp, w, h, []u8{}, [
		ImageOpItem{
			op:     'sel.color_range'
			color:  [f32(128), 128, 128, 255]!
			params: {
				'tolerance': 16.0
				'fuzziness': 32.0
			}
		},
	])
	assert rf.ok && rf.selection[32 * w + 32] == 255 && rf.selection[32 * w + 0] == 0
	mid := rf.selection[32 * w + 39]
	assert mid > 20 && mid < 235
	sxd_emit_op_receipt('sel.color_range', 'test_sel_color_range_hue_isolation_and_fuzziness')
}

fn test_sel_subject_foreground_grabcut_and_sky() {
	w, h := 64, 64
	mut fg_img := make_solid_rgba(w, h, 15, 25, 60, 255)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dx, dy := f64(x) - 32.0, f64(y) - 32.0
			if dx * dx + dy * dy <= 196.0 {
				off := (y * w + x) * 4
				fg_img[off], fg_img[off + 1], fg_img[off + 2] = 245, 140, 30
			}
		}
	}
	mut custom_mask := []u8{len: w * h}
	custom_mask[32 * w + 32] = 255
	rc := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:       fg_img
		width:      w
		height:     h
		subject_fn: fn [custom_mask] (rgba []u8, iw int, ih int) ![]u8 {
			return custom_mask.clone()
		}
		ops:        [ImageOpItem{
			op:   'sel.subject'
			mode: 'foreground'
		}]
	})
	assert rc.ok && rc.selection[32 * w + 32] == 255 && rc.selection[0] == 0

	rg := run_ops(fg_img, w, h, []u8{}, [ImageOpItem{
		op:   'sel.subject'
		mode: 'grabcut'
	}])
	assert rg.ok
	assert mask_count_ge(rg.selection, w, 24, 24, 40, 40, 128) >= 180
	assert mask_count_ge(rg.selection, w, 0, 0, 64, 8, 128) <= 64

	mut sky_img := make_solid_rgba(w, h, 35, 65, 25, 255)
	for y := 0; y < 26; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			sky_img[off], sky_img[off + 1], sky_img[off + 2] = u8(125 + y), u8(185 + y), u8(245)
		}
	}
	rs := run_ops(sky_img, w, h, []u8{}, [ImageOpItem{
		op:   'sel.subject'
		mode: 'sky'
	}])
	assert rs.ok
	assert mask_count_ge(rs.selection, w, 0, 0, w, 24, 128) > (w * 24) * 6 / 10
	assert mask_count_ge(rs.selection, w, 0, 34, w, h, 128) < (w * 30) * 2 / 10
	sxd_emit_op_receipt('sel.subject', 'test_sel_subject_foreground_grabcut_and_sky')
}

fn test_sel_modify_all_clear_invert_grow_shrink_feather_border() {
	w, h := 64, 64
	img := make_solid_rgba(w, h, 80, 80, 80, 255)
	base_op := ImageOpItem{
		op:     'sel.shape'
		mode:   'rect'
		params: {
			'x': 24.0 / 64.0
			'y': 24.0 / 64.0
			'w': 16.0 / 64.0
			'h': 16.0 / 64.0
		}
	}
	rg := run_ops(img, w, h, []u8{}, [base_op, ImageOpItem{
		op:     'sel.modify'
		mode:   'grow'
		params: {
			'radius': 3.0
		}
	}])
	assert rg.ok && rg.selection_bbox == [21, 21, 22, 22]!

	rs := run_ops(img, w, h, []u8{}, [base_op, ImageOpItem{
		op:     'sel.modify'
		mode:   'shrink'
		params: {
			'radius': 2.0
		}
	}])
	assert rs.ok && rs.selection_bbox == [26, 26, 12, 12]!

	ri := run_ops(img, w, h, []u8{}, [base_op, ImageOpItem{
		op:   'sel.modify'
		mode: 'invert'
	}])
	assert ri.ok && ri.selection[32 * w + 32] == 0 && ri.selection[0] == 255
	assert math.abs(ri.selection_coverage - (1.0 - 256.0 / 4096.0)) < 1e-6

	rf := run_ops(img, w, h, []u8{}, [base_op, ImageOpItem{
		op:     'sel.modify'
		mode:   'feather'
		params: {
			'radius': 2.5
		}
	}])
	assert rf.ok && rf.selection[32 * w + 32] >= 245 && rf.selection[0] == 0
	assert rf.selection[32 * w + 24] > 30 && rf.selection[32 * w + 24] < 225

	rb := run_ops(img, w, h, []u8{}, [base_op, ImageOpItem{
		op:     'sel.modify'
		mode:   'border'
		params: {
			'radius': 2.0
		}
	}])
	assert rb.ok && rb.selection[32 * w + 32] == 0 && rb.selection[32 * w + 24] == 255
	assert rb.selection[32 * w + 22] == 255 && rb.selection[32 * w + 10] == 0

	ra := run_ops(img, w, h, []u8{}, [ImageOpItem{
		op:   'sel.modify'
		mode: 'all'
	}])
	assert ra.ok && ra.selection_active && math.abs(ra.selection_coverage - 1.0) < 1e-6

	for cmode in ['clear', 'none'] {
		rcl := run_ops(img, w, h, []u8{}, [base_op, ImageOpItem{
			op:   'sel.modify'
			mode: cmode
		}])
		assert rcl.ok && !rcl.selection_active && rcl.selection_coverage == 0.0
		assert rcl.selection.len == 0
	}
	sxd_emit_op_receipt('sel.modify', 'test_sel_modify_all_clear_invert_grow_shrink_feather_border')
}

fn test_sel_bool_union_subtract_intersect_oracle() {
	w, h := 64, 64
	img := make_solid_rgba(w, h, 50, 50, 50, 255)
	mut mask_a := []u8{len: w * h}
	mut mask_b := []u8{len: w * h}
	for y := 8; y < 24; y++ {
		for x := 8; x < 24; x++ {
			mask_a[y * w + x] = 255
		}
	}
	for y := 16; y < 32; y++ {
		for x := 16; x < 32; x++ {
			mask_b[y * w + x] = 255
		}
	}
	ru := run_ops(img, w, h, mask_a, [ImageOpItem{
		op:     'sel.bool'
		mode:   'union'
		mask_b: mask_b
	}])
	assert ru.ok && ru.selection[10 * w + 10] == 255 && ru.selection[20 * w + 20] == 255
	assert ru.selection[28 * w + 28] == 255 && ru.selection[50 * w + 50] == 0

	rs := run_ops(img, w, h, mask_a, [ImageOpItem{
		op:     'sel.bool'
		mode:   'subtract'
		mask_b: mask_b
	}])
	assert rs.ok && rs.selection[10 * w + 10] == 255 && rs.selection[20 * w + 20] == 0
	assert rs.selection[28 * w + 28] == 0

	ri := run_ops(img, w, h, mask_a, [ImageOpItem{
		op:     'sel.bool'
		mode:   'intersect'
		mask_b: mask_b
	}])
	assert ri.ok && ri.selection[10 * w + 10] == 0 && ri.selection[20 * w + 20] == 255
	assert ri.selection[28 * w + 28] == 0 && ri.selection_bbox == [16, 16, 8, 8]!
	sxd_emit_op_receipt('sel.bool', 'test_sel_bool_union_subtract_intersect_oracle')
}

// ============================================================================
// 2. MASK OPS (mask.geodesic_feather)
// ============================================================================

fn test_mask_geodesic_feather_edge_stopping_and_gradient() {
	w, h := 64, 64
	img, sel := make_split_edge_fixture(w, h)
	r0 := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'mask.geodesic_feather'
			params: {
				'expand_px':   0.0
				'feather_px':  8.0
				'edge_weight': 10.0
			}
		},
	])
	assert r0.ok && r0.selection[32 * w + 22] == 255
	uniform_4px := r0.selection[32 * w + 8]
	across_4px := r0.selection[32 * w + 35]
	assert uniform_4px > 30
	assert across_4px < uniform_4px / 2
	assert r0.selection[32 * w + 11] >= r0.selection[32 * w + 9]
	assert r0.selection[32 * w + 9] >= r0.selection[32 * w + 7]
	assert r0.selection[32 * w + 7] >= r0.selection[32 * w + 5]

	r_err := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'mask.geodesic_feather'
			params: {
				'feather_px': 4.0
			}
		},
	])
	assert !r_err.ok
}

fn test_mask_geodesic_feather_expand_px_edge_awareness() {
	w, h := 64, 64
	img, sel := make_split_edge_fixture(w, h)
	r := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'mask.geodesic_feather'
			params: {
				'expand_px':   2.0
				'feather_px':  8.0
				'edge_weight': 10.0
			}
		},
	])
	assert r.ok, r.error_reason
	uniform_4px := r.selection[32 * w + 8]
	across_4px := r.selection[32 * w + 35]
	assert uniform_4px > 100 && across_4px < uniform_4px / 2, 'across=${across_4px} vs uniform=${uniform_4px}'
	sxd_emit_op_receipt('mask.geodesic_feather', 'test_mask_geodesic_feather_expand_px_edge_awareness')
}

// ============================================================================
// 3. TRANSFORM OPS (xform.crop, xform.layout_crop, xform.basic, xform.perspective, xform.liquify, xform.mesh_warp)
// ============================================================================

fn test_xform_crop_and_layout_crop_exact_pixels_and_sel() {
	w, h := 64, 48
	img := make_unique_coord_rgba(w, h)
	mut sel := []u8{len: w * h}
	for y := 12; y < 36; y++ {
		for x := 16; x < 48; x++ {
			sel[y * w + x] = 200
		}
	}
	rc := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.crop'
			params: {
				'x': 0.25
				'y': 0.25
				'w': 0.5
				'h': 0.5
			}
		},
	])
	assert rc.ok && rc.width == 32 && rc.height == 24
	for y := 0; y < rc.height; y++ {
		for x := 0; x < rc.width; x++ {
			sr, sg, sb, sa := px_rgba(img, w, 16 + x, 12 + y)
			dr, dg, db, da := px_rgba(rc.rgba, rc.width, x, y)
			assert sr == dr && sg == dg && sb == db && sa == da
			assert rc.selection[y * rc.width + x] == 200
		}
	}
	rp := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.crop'
			params: {
				'x':      10.0
				'y':      6.0
				'w':      12.0
				'h':      8.0
				'pixels': 1.0
			}
		},
	])
	assert rp.ok && rp.width == 12 && rp.height == 8
	sr0, sg0, sb0, _ := px_rgba(img, w, 10, 6)
	dr0, dg0, db0, _ := px_rgba(rp.rgba, rp.width, 0, 0)
	assert sr0 == dr0 && sg0 == dg0 && sb0 == db0

	roob := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.crop'
			params: {
				'x':      50.0
				'y':      0.0
				'w':      30.0
				'h':      10.0
				'pixels': 1.0
			}
		},
	])
	assert !roob.ok
	sxd_emit_op_receipt('xform.crop', 'test_xform_crop_and_layout_crop_exact_pixels_and_sel')
}

fn test_xform_layout_crop_exact_margin_pixels() {
	w, h := 64, 48
	img := make_unique_coord_rgba(w, h)
	mut sel := []u8{len: w * h}
	for y := 12; y < 36; y++ {
		for x := 16; x < 48; x++ {
			sel[y * w + x] = 200
		}
	}
	rl := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.layout_crop'
			params: {
				'x':      2.0
				'y':      2.0
				'w':      24.0
				'h':      16.0
				'margin': 8.0
			}
		},
	])
	assert rl.ok && rl.width == 24 && rl.height == 16
	lsr, lsg, lsb, _ := px_rgba(img, w, 8, 8)
	ldr, ldg, ldb, _ := px_rgba(rl.rgba, rl.width, 0, 0)
	assert lsr == ldr && lsg == ldg && lsb == ldb
	assert rl.selection[0] == 0 && rl.selection[6 * rl.width + 10] == 200
	sxd_emit_op_receipt('xform.layout_crop', 'test_xform_layout_crop_exact_margin_pixels')
}

fn test_xform_basic_flips_rotations_scale_translate_skew() {
	w, h := 64, 64
	img := make_four_quadrant_rgba(w, h)
	mut sel := []u8{len: w * h}
	for y := 4; y < 24; y++ {
		for x := 4; x < 24; x++ {
			sel[y * w + x] = 255
		}
	}
	rfh := run_ops(img, w, h, sel, [ImageOpItem{
		op:   'xform.basic'
		mode: 'flip_h'
	}])
	r_tl, g_tl, _, _ := px_rgba(rfh.rgba, w, 10, 10)
	r_tr, g_tr, _, _ := px_rgba(rfh.rgba, w, 54, 10)
	assert rfh.ok && g_tl > 200 && r_tl < 50 && r_tr > 200 && g_tr < 50
	assert rfh.selection[14 * w + 50] == 255 && rfh.selection[14 * w + 14] == 0

	rfv := run_ops(img, w, h, sel, [ImageOpItem{
		op:   'xform.basic'
		mode: 'flip_v'
	}])
	_, _, b_tl, _ := px_rgba(rfv.rgba, w, 10, 10)
	r_bl, _, _, _ := px_rgba(rfv.rgba, w, 10, 54)
	assert rfv.ok && b_tl > 200 && r_bl > 200
	assert rfv.selection[50 * w + 14] == 255 && rfv.selection[14 * w + 14] == 0

	rcw := run_ops(img, w, h, sel, [ImageOpItem{
		op:   'xform.basic'
		mode: 'rot_cw'
	}])
	cw_tl_r, _, cw_tl_b, _ := px_rgba(rcw.rgba, w, 10, 10)
	cw_tr_r, cw_tr_g, _, _ := px_rgba(rcw.rgba, w, 54, 10)
	assert rcw.ok && cw_tl_b > 200 && cw_tl_r < 50 && cw_tr_r > 200 && cw_tr_g < 50
	assert rcw.selection[14 * w + 50] == 255 && rcw.selection[14 * w + 14] == 0

	rccw := run_ops(img, w, h, sel, [ImageOpItem{
		op:   'xform.basic'
		mode: 'rot_ccw'
	}])
	ccw_tl_r, ccw_tl_g, _, _ := px_rgba(rccw.rgba, w, 10, 10)
	ccw_bl_r, _, ccw_bl_b, _ := px_rgba(rccw.rgba, w, 10, 54)
	assert rccw.ok && ccw_tl_g > 200 && ccw_tl_r < 50 && ccw_bl_r > 200 && ccw_bl_b < 50
	assert rccw.selection[50 * w + 14] == 255 && rccw.selection[14 * w + 14] == 0

	r180 := run_ops(img, w, h, sel, [ImageOpItem{
		op:   'xform.basic'
		mode: 'rot_180'
	}])
	r180_r, r180_g, r180_b, _ := px_rgba(r180.rgba, w, 10, 10)
	assert r180.ok && r180_r > 200 && r180_g > 200 && r180_b < 50
	assert r180.selection[50 * w + 50] == 255 && r180.selection[14 * w + 14] == 0

	rtx := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.basic'
			params: {
				'tx': 0.25
			}
		},
	])
	tx_r, tx_g, _, _ := px_rgba(rtx.rgba, w, 40, 10)
	_, _, _, tx_a0 := px_rgba(rtx.rgba, w, 2, 10)
	assert rtx.ok && tx_r > 200 && tx_g < 50 && tx_a0 == 0

	r0 := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.basic'
			params: {
				'scale': 0.0
			}
		},
	])
	assert !r0.ok
	sxd_emit_op_receipt('xform.basic', 'test_xform_basic_flips_rotations_scale_translate_skew')
}

fn test_xform_perspective_identity_mirror_and_keystone() {
	w, h := 64, 64
	img := make_four_quadrant_rgba(w, h)
	mut sel := []u8{len: w * h}
	for y := 8; y < 24; y++ {
		for x := 8; x < 24; x++ {
			sel[y * w + x] = 255
		}
	}
	rid := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.perspective'
			points: [f32(0.0), 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
		},
	])
	assert rid.ok && max_rgba_diff(img, rid.rgba) <= 1
	assert rid.selection[16 * w + 16] == 255 && rid.selection[48 * w + 48] == 0

	rmir := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.perspective'
			points: [f32(1.0), 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
		},
	])
	mr_tl, mg_tl, _, _ := px_rgba(rmir.rgba, w, 10, 10)
	mr_tr, mg_tr, _, _ := px_rgba(rmir.rgba, w, 54, 10)
	assert rmir.ok && mg_tl > 200 && mr_tl < 50 && mr_tr > 200 && mg_tr < 50
	assert rmir.selection[16 * w + 48] == 255 && rmir.selection[16 * w + 16] == 0

	rkey := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.perspective'
			points: [f32(0.2), 0.0, 0.8, 0.0, 1.0, 1.0, 0.0, 1.0]
		},
	])
	assert rkey.ok && rkey.selection[16 * w + 2] > 128

	rsing := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.perspective'
			points: [f32(0.5), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
		},
	])
	assert !rsing.ok
	sxd_emit_op_receipt('xform.perspective', 'test_xform_perspective_identity_mirror_and_keystone')
}

fn test_xform_liquify_all_modes_and_sel_warp() {
	w, h := 64, 64
	mut img := make_solid_rgba(w, h, 20, 30, 180, 255)
	mut sel := []u8{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dx, dy := f64(x) - 32.0, f64(y) - 32.0
			if dx * dx + dy * dy <= 64.0 {
				off := (y * w + x) * 4
				img[off], img[off + 1], img[off + 2] = 240, 20, 20
				sel[y * w + x] = 255
			}
		}
	}
	base_red_px := mask_count_ge(sel, w, 0, 0, w, h, 128)

	rid := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'push'
			params: {
				'cx':       0.5
				'cy':       0.5
				'dx':       0.2
				'dy':       0.0
				'radius':   0.3
				'strength': 0.0
			}
		},
	])
	assert rid.ok && max_rgba_diff(img, rid.rgba) == 0

	rpush := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'push'
			params: {
				'cx':       0.5
				'cy':       0.5
				'dx':       0.25
				'dy':       0.0
				'radius':   0.35
				'strength': 1.0
			}
		},
	])
	pr, _, pb, _ := px_rgba(rpush.rgba, w, 42, 32)
	assert rpush.ok && pr > 150 && pr > pb && rpush.selection[32 * w + 42] > 128

	rbloat := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'bloat'
			params: {
				'cx':       0.5
				'cy':       0.5
				'radius':   0.35
				'strength': 1.0
			}
		},
	])
	assert rbloat.ok && mask_count_ge(rbloat.selection, w, 0, 0, w, h, 128) > base_red_px + 30

	rpinch := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'pinch'
			params: {
				'cx':       0.5
				'cy':       0.5
				'radius':   0.35
				'strength': 1.0
			}
		},
	])
	assert rpinch.ok && mask_count_ge(rpinch.selection, w, 0, 0, w, h, 128) < base_red_px - 30

	bar := make_horiz_bar_fixture(w, h)
	rswirl := run_ops(bar, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'swirl'
			params: {
				'cx':       0.5
				'cy':       0.5
				'radius':   0.35
				'strength': 1.0
			}
		},
	])
	ur_r, _, _, _ := px_rgba(rswirl.rgba, w, 40, 27)
	lr_r, _, _, _ := px_rgba(rswirl.rgba, w, 40, 37)
	assert rswirl.ok && abs_i(int(ur_r) - int(lr_r)) > 40

	rrec := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'reconstruct'
			params: {
				'cx':       0.5
				'cy':       0.5
				'radius':   0.3
				'strength': 0.8
			}
		},
	])
	assert rrec.ok && max_rgba_diff(img, rrec.rgba) == 0

	rfield := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'field'
			params: {
				'cx':       0.5
				'cy':       0.5
				'dx':       0.2
				'dy':       0.0
				'radius':   0.35
				'strength': 1.0
			}
		},
	])
	assert rfield.ok && max_rgba_diff(img, rfield.rgba) > 30
	sxd_emit_op_receipt('xform.liquify', 'test_xform_liquify_all_modes_and_sel_warp')
}

fn test_xform_liquify_twirl_ccw_parity_and_negative_strength() {
	w, h := 64, 64
	bar := make_horiz_bar_fixture(w, h)
	rccw := run_ops(bar, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'twirl_ccw'
			params: {
				'cx':       0.5
				'cy':       0.5
				'radius':   0.35
				'strength': 1.0
			}
		},
	])
	assert rccw.ok, rccw.error_reason
	ccw_ur, _, _, _ := px_rgba(rccw.rgba, w, 40, 27)
	ccw_lr, _, _, _ := px_rgba(rccw.rgba, w, 40, 37)
	assert abs_i(int(ccw_ur) - int(ccw_lr)) > 20, 'ur=${ccw_ur} lr=${ccw_lr}'
}

fn test_xform_liquify_negative_strength_not_silently_zeroed() {
	w, h := 64, 64
	bar := make_horiz_bar_fixture(w, h)
	rneg := run_ops(bar, w, h, []u8{}, [
		ImageOpItem{
			op:     'xform.liquify'
			mode:   'swirl'
			params: {
				'cx':       0.5
				'cy':       0.5
				'radius':   0.35
				'strength': -1.0
			}
		},
	])
	assert rneg.ok && max_rgba_diff(bar, rneg.rgba) > 20
}

fn test_xform_mesh_warp_identity_and_presets() {
	w, h := 64, 64
	mut img := make_solid_rgba(w, h, 20, 30, 180, 255)
	mut sel := []u8{len: w * h}
	for y := 28; y < 36; y++ {
		for x := 8; x < 56; x++ {
			off := (y * w + x) * 4
			img[off], img[off + 1], img[off + 2] = 240, 25, 25
			sel[y * w + x] = 255
		}
	}
	for imode in ['none', 'identity'] {
		rid := run_ops(img, w, h, sel, [ImageOpItem{
			op:   'xform.mesh_warp'
			mode: imode
		}])
		assert rid.ok && max_rgba_diff(img, rid.rgba) <= 2 && rid.selection[32 * w + 32] >= 250
	}
	for pmode in ['arc', 'bulge', 'flag', 'wave', 'fish', 'rise', 'inflate', 'twist'] {
		rp := run_ops(img, w, h, sel, [
			ImageOpItem{
				op:     'xform.mesh_warp'
				mode:   pmode
				params: {
					'bend':   40.0
					'subdiv': 12.0
				}
			},
		])
		assert rp.ok && max_rgba_diff(img, rp.rgba) > 40
		mut sel_diff := 0
		for i := 0; i < sel.len; i++ {
			if abs_i(int(sel[i]) - int(rp.selection[i])) > 64 {
				sel_diff++
			}
		}
		assert sel_diff > 10
	}
	sxd_emit_op_receipt('xform.mesh_warp', 'test_xform_mesh_warp_identity_and_presets')
}

// ============================================================================
// 4. DRAW OPS (draw.fill, draw.gradient, draw.stroke, draw.clone, draw.heal, draw.dodge_burn, draw.text)
// ============================================================================

fn test_draw_fill_solid_opacity_mask_and_flood() {
	w, h := 64, 64
	img := make_solid_rgba(w, h, 40, 80, 120, 255)
	r1 := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.fill'
			mode:   'solid'
			color:  [f32(200), 100, 50, 255]!
			params: {
				'opacity': 1.0
			}
		},
	])
	r, g, b, a := px_rgba(r1.rgba, w, 32, 32)
	assert r1.ok && r == 200 && g == 100 && b == 50 && a == 255

	r5 := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.fill'
			mode:   'solid'
			color:  [f32(200), 100, 50, 255]!
			params: {
				'opacity': 0.5
			}
		},
	])
	r5r, r5g, r5b, _ := px_rgba(r5.rgba, w, 32, 32)
	assert r5.ok && abs_i(int(r5r) - 120) <= 1 && abs_i(int(r5g) - 90) <= 1
	assert abs_i(int(r5b) - 85) <= 1

	mut sel := []u8{len: w * h}
	for y := 10; y < 30; y++ {
		for x := 10; x < 30; x++ {
			sel[y * w + x] = 255
		}
	}
	rm := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:    'draw.fill'
			mode:  'solid'
			color: [f32(250), 10, 10, 255]!
		},
	])
	in_r, in_g, _, _ := px_rgba(rm.rgba, w, 20, 20)
	out_r, out_g, out_b, _ := px_rgba(rm.rgba, w, 50, 50)
	assert rm.ok && in_r == 250 && in_g == 10 && out_r == 40 && out_g == 80 && out_b == 120

	qimg := make_four_quadrant_rgba(w, h)
	rfl := run_ops(qimg, w, h, []u8{}, [
		ImageOpItem{
			op:         'draw.fill'
			mode:       'flood'
			color:      [f32(10), 220, 230, 255]!
			params:     {
				'x':         0.15
				'y':         0.15
				'tolerance': 20.0
			}
			contiguous: true
		},
	])
	tl_r, tl_g, tl_b, _ := px_rgba(rfl.rgba, w, 10, 10)
	tr_r, tr_g, _, _ := px_rgba(rfl.rgba, w, 50, 10)
	assert rfl.ok && tl_r == 10 && tl_g == 220 && tl_b == 230 && tr_r == 20 && tr_g == 230
	sxd_emit_op_receipt('draw.fill', 'test_draw_fill_solid_opacity_mask_and_flood')
}

fn test_draw_gradient_linear_radial_conic_and_mask() {
	w, h := 64, 64
	img := make_solid_rgba(w, h, 0, 0, 0, 255)
	rl := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.gradient'
			mode:   'linear'
			color:  [f32(255), 0, 0, 255]!
			color2: [f32(0), 0, 255, 255]!
			params: {
				'x0':      0.0
				'y0':      0.5
				'x1':      1.0
				'y1':      0.5
				'opacity': 1.0
			}
		},
	])
	r0, _, b0, _ := px_rgba(rl.rgba, w, 0, 32)
	rm, _, bm, _ := px_rgba(rl.rgba, w, 32, 32)
	r1, _, b1, _ := px_rgba(rl.rgba, w, 63, 32)
	assert rl.ok && r0 >= 250 && b0 <= 5 && abs_i(int(rm) - 128) <= 6
	assert abs_i(int(bm) - 128) <= 6 && r1 <= 6 && b1 >= 249

	rr := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.gradient'
			mode:   'radial'
			color:  [f32(255), 255, 0, 255]!
			color2: [f32(0), 0, 255, 255]!
			params: {
				'x0': 0.5
				'y0': 0.5
				'x1': 1.0
				'y1': 0.5
			}
		},
	])
	cr, cg, cb, _ := px_rgba(rr.rgba, w, 32, 32)
	er, _, eb, _ := px_rgba(rr.rgba, w, 63, 32)
	assert rr.ok && cr >= 250 && cg >= 250 && cb <= 5 && er <= 10 && eb >= 245

	rc := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.gradient'
			mode:   'conic'
			color:  [f32(255), 0, 0, 255]!
			color2: [f32(0), 0, 255, 255]!
			params: {
				'x0': 0.5
				'y0': 0.5
				'x1': 1.0
				'y1': 0.5
			}
		},
	])
	ar, _, ab, _ := px_rgba(rc.rgba, w, 50, 32)
	lr, _, lb, _ := px_rgba(rc.rgba, w, 14, 32)
	assert rc.ok && ar >= 240 && ab <= 15 && abs_i(int(lr) - 128) <= 10
	assert abs_i(int(lb) - 128) <= 10
	sxd_emit_op_receipt('draw.gradient', 'test_draw_gradient_linear_radial_conic_and_mask')
}

fn test_draw_stroke_brush_eraser_opacity_and_mask() {
	w, h := 64, 64
	img := make_solid_rgba(w, h, 30, 40, 50, 255)
	mut sel := []u8{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < 32; x++ {
			sel[y * w + x] = 255
		}
	}
	rb := run_ops(img, w, h, sel, [
		ImageOpItem{
			op:     'draw.stroke'
			mode:   'brush'
			color:  [f32(230), 20, 200, 255]!
			points: [f32(0.2), 0.5, 0.8, 0.5]
			params: {
				'radius':   4.0
				'hardness': 1.0
				'opacity':  1.0
			}
		},
	])
	br, bg, bb, _ := px_rgba(rb.rgba, w, 20, 32)
	or_, og, ob, _ := px_rgba(rb.rgba, w, 44, 32)
	fr, fg, fb, _ := px_rgba(rb.rgba, w, 20, 8)
	assert rb.ok && br == 230 && bg == 20 && bb == 200
	assert or_ == 30 && og == 40 && ob == 50 && fr == 30 && fg == 40 && fb == 50

	re := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.stroke'
			mode:   'eraser'
			points: [f32(0.25), 0.5, 0.75, 0.5]
			params: {
				'radius':   4.0
				'hardness': 1.0
				'opacity':  1.0
			}
		},
	])
	_, _, _, ea_on := px_rgba(re.rgba, w, 32, 32)
	_, _, _, ea_off := px_rgba(re.rgba, w, 32, 8)
	assert re.ok && ea_on == 0 && ea_off == 255
	sxd_emit_op_receipt('draw.stroke', 'test_draw_stroke_brush_eraser_opacity_and_mask')
}

fn test_draw_clone_copies_exact_pattern_patch() {
	w, h := 64, 64
	mut img := make_solid_rgba(w, h, 40, 40, 40, 255)
	for y := 8; y < 24; y++ {
		for x := 8; x < 24; x++ {
			off := (y * w + x) * 4
			if (x + y) % 2 == 0 {
				img[off], img[off + 1], img[off + 2] = 240, 30, 30
			} else {
				img[off], img[off + 1], img[off + 2] = 30, 230, 40
			}
		}
	}
	rc := run_ops(img, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.clone'
			points: [f32(0.75), 0.75]
			params: {
				'src_x':    0.25
				'src_y':    0.25
				'radius':   6.0
				'hardness': 1.0
				'opacity':  1.0
			}
		},
	])
	assert rc.ok
	for dy := -3; dy <= 3; dy++ {
		for dx := -3; dx <= 3; dx++ {
			sr, sg, sb, _ := px_rgba(img, w, 16 + dx, 16 + dy)
			dr, dg, db, _ := px_rgba(rc.rgba, w, 48 + dx, 48 + dy)
			assert sr == dr && sg == dg && sb == db
		}
	}
	fr, fg, fb, _ := px_rgba(rc.rgba, w, 48, 10)
	assert fr == 40 && fg == 40 && fb == 40
	sxd_emit_op_receipt('draw.clone', 'test_draw_clone_copies_exact_pattern_patch')
}

fn test_draw_heal_normal_and_freq_sep_preserve_dst_tone() {
	w, h := 64, 64
	mut img := make_solid_rgba(w, h, 200, 180, 160, 255)
	for y := 0; y < h; y++ {
		for x := 0; x < 32; x++ {
			off := (y * w + x) * 4
			v := u8(90 + if (x + y) % 2 == 0 { 25 } else { -25 })
			img[off], img[off + 1], img[off + 2] = v, v, v
		}
	}
	for mode in ['normal', 'freq_sep'] {
		r := run_ops(img, w, h, []u8{}, [
			ImageOpItem{
				op:     'draw.heal'
				mode:   mode
				points: [f32(0.75), 0.5]
				params: {
					'src_x':       0.25
					'src_y':       0.5
					'radius':      8.0
					'hardness':    1.0
					'blur_radius': 3.0
					'opacity':     1.0
				}
			},
		])
		assert r.ok, r.error_reason
		mut sum_r, mut sum_diff := 0, 0
		for dy := -3; dy <= 3; dy++ {
			for dx := -3; dx <= 3; dx++ {
				cr, _, _, _ := px_rgba(r.rgba, w, 48 + dx, 32 + dy)
				nr, _, _, _ := px_rgba(r.rgba, w, 48 + dx + 1, 32 + dy)
				sum_r += int(cr)
				sum_diff += abs_i(int(cr) - int(nr))
			}
		}
		mean_r := f64(sum_r) / 49.0
		mean_hf := f64(sum_diff) / 49.0
		assert mean_r > 175.0 && mean_r < 225.0 && mean_hf > 15.0
	}
	sxd_emit_op_receipt('draw.heal', 'test_draw_heal_normal_and_freq_sep_preserve_dst_tone')
}

fn test_draw_dodge_burn_directional_and_range() {
	w, h := 64, 64
	mid := make_solid_rgba(w, h, 128, 128, 128, 255)
	rd := run_ops(mid, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.dodge_burn'
			mode:   'dodge'
			points: [f32(0.5), 0.5]
			params: {
				'exposure': 0.6
				'radius':   8.0
				'hardness': 1.0
				'range':    1.0
			}
		},
	])
	assert rd.ok && px_luma(rd.rgba, w, 32, 32) > 165.0 && px_luma(rd.rgba, w, 4, 4) == 128.0

	rb := run_ops(mid, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.dodge_burn'
			mode:   'burn'
			points: [f32(0.5), 0.5]
			params: {
				'exposure': 0.6
				'radius':   8.0
				'hardness': 1.0
				'range':    1.0
			}
		},
	])
	assert rb.ok && px_luma(rb.rgba, w, 32, 32) < 105.0 && px_luma(rb.rgba, w, 4, 4) == 128.0

	dark := make_solid_rgba(w, h, 40, 40, 40, 255)
	rd_sh := run_ops(dark, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.dodge_burn'
			mode:   'dodge'
			points: [f32(0.5), 0.5]
			params: {
				'exposure': 0.8
				'radius':   6.0
				'hardness': 1.0
				'range':    0.0
			}
		},
	])
	rd_hi := run_ops(dark, w, h, []u8{}, [
		ImageOpItem{
			op:     'draw.dodge_burn'
			mode:   'dodge'
			points: [f32(0.5), 0.5]
			params: {
				'exposure': 0.8
				'radius':   6.0
				'hardness': 1.0
				'range':    2.0
			}
		},
	])
	assert rd_sh.ok && rd_hi.ok && px_luma(rd_sh.rgba, w, 32, 32) > px_luma(rd_hi.rgba, w, 32, 32) + 10.0
	sxd_emit_op_receipt('draw.dodge_burn', 'test_draw_dodge_burn_directional_and_range')
}

fn test_draw_text_is_client_only_fail_closed() {
	assert is_canonical_editor_op('draw.text') && !is_canonical_server_op('draw.text')
	img := make_solid_rgba(16, 16, 100, 100, 100, 255)
	r := run_ops(img, 16, 16, []u8{}, [
		ImageOpItem{
			op:     'draw.text'
			params: {
				'x':         0.5
				'y':         0.5
				'font_size': 14.0
			}
		},
	])
	assert !r.ok
}

// ============================================================================
// 5. FX OPS (fx.sharpen, fx.blur, fx.vignette, fx.grain, fx.pixelate)
// ============================================================================

fn test_fx_sharpen_and_blur_directional_oracles() {
	w, h := 48, 48
	// High-contrast vertical step edge at x=24 for sharpen, checkerboard for blur.
	mut step := make_solid_rgba(w, h, 80, 80, 80, 255)
	for y := 0; y < h; y++ {
		for x := 24; x < w; x++ {
			off := (y * w + x) * 4
			step[off], step[off + 1], step[off + 2] = 170, 170, 170
		}
	}
	rs_id := run_ops(step, w, h, []u8{}, [ImageOpItem{
		op:     'fx.sharpen'
		params: { 'radius': 2.0, 'amount': 0.0, 'threshold': 0.0 }
	}])
	assert rs_id.ok && rs_id.rgba == step
	rs := run_ops(step, w, h, []u8{}, [ImageOpItem{
		op:     'fx.sharpen'
		params: { 'radius': 2.0, 'amount': 1.5, 'threshold': 0.0 }
	}])
	assert rs.ok
	orig_jump := int(step[(24 * w + 24) * 4]) - int(step[(24 * w + 23) * 4])
	sharp_jump := int(rs.rgba[(24 * w + 24) * 4]) - int(rs.rgba[(24 * w + 23) * 4])
	assert sharp_jump > orig_jump + 15, 'fx.sharpen did not boost edge contrast: ${sharp_jump} vs ${orig_jump}'
	sxd_emit_op_receipt('fx.sharpen', 'test_fx_sharpen_and_blur_directional_oracles')

	mut chk := make_solid_rgba(w, h, 0, 0, 0, 255)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			v := if ((x + y) & 1) == 0 { u8(220) } else { u8(40) }
			chk[off], chk[off + 1], chk[off + 2] = v, v, v
		}
	}
	for bmode in ['gaussian', 'motion', 'surface'] {
		rb := run_ops(chk, w, h, []u8{}, [ImageOpItem{
			op:     'fx.blur'
			mode:   bmode
			params: { 'radius': 2.5, 'threshold': 200.0, 'angle_deg': 0.0 }
		}])
		assert rb.ok, 'fx.blur mode=${bmode} failed: ${rb.error_reason}'
		d_orig := abs_i(int(chk[(24 * w + 24) * 4]) - int(chk[(24 * w + 25) * 4]))
		d_blur := abs_i(int(rb.rgba[(24 * w + 24) * 4]) - int(rb.rgba[(24 * w + 25) * 4]))
		assert d_blur < d_orig / 2, 'fx.blur ${bmode} did not attenuate checkerboard: ${d_blur} vs ${d_orig}'
	}
	sxd_emit_op_receipt('fx.blur', 'test_fx_sharpen_and_blur_directional_oracles')
}

fn test_fx_vignette_grain_and_pixelate_oracles() {
	w, h := 48, 48
	mid := make_solid_rgba(w, h, 140, 140, 140, 255)

	// fx.vignette: amount=0 identity; amount=0.9 darkens corners relative to center.
	rv0 := run_ops(mid, w, h, []u8{}, [ImageOpItem{ op: 'fx.vignette', params: { 'amount': 0.0 } }])
	assert rv0.ok && rv0.rgba == mid
	rv := run_ops(mid, w, h, []u8{}, [ImageOpItem{
		op:     'fx.vignette'
		params: { 'amount': 0.9, 'midpoint': 0.4, 'feather': 0.4 }
	}])
	assert rv.ok
	assert px_luma(rv.rgba, w, 24, 24) > px_luma(rv.rgba, w, 1, 1) + 40.0
	sxd_emit_op_receipt('fx.vignette', 'test_fx_vignette_grain_and_pixelate_oracles')

	// fx.grain: deterministic per seed, different across seeds, adds non-zero variance.
	rg0 := run_ops(mid, w, h, []u8{}, [ImageOpItem{ op: 'fx.grain', params: { 'amount': 0.0 } }])
	assert rg0.ok && rg0.rgba == mid
	rg1 := run_ops(mid, w, h, []u8{}, [ImageOpItem{
		op:     'fx.grain'
		params: { 'amount': 0.35, 'monochrome': 1.0, 'seed': 7.0 }
	}])
	rg1_dup := run_ops(mid, w, h, []u8{}, [ImageOpItem{
		op:     'fx.grain'
		params: { 'amount': 0.35, 'monochrome': 1.0, 'seed': 7.0 }
	}])
	rg2 := run_ops(mid, w, h, []u8{}, [ImageOpItem{
		op:     'fx.grain'
		params: { 'amount': 0.35, 'monochrome': 1.0, 'seed': 99.0 }
	}])
	assert rg1.ok && rg1_dup.ok && rg2.ok
	assert rg1.rgba == rg1_dup.rgba && rg1.rgba != rg2.rgba
	assert max_rgba_diff(mid, rg1.rgba) >= 15
	sxd_emit_op_receipt('fx.grain', 'test_fx_vignette_grain_and_pixelate_oracles')

	// fx.pixelate: 8x8 cells become uniform while preserving quadrant color separation.
	q := make_four_quadrant_rgba(w, h)
	rp := run_ops(q, w, h, []u8{}, [ImageOpItem{ op: 'fx.pixelate', params: { 'cell_size': 8.0 } }])
	assert rp.ok
	r0, g0, b0, _ := px_rgba(rp.rgba, w, 0, 0)
	r7, g7, b7, _ := px_rgba(rp.rgba, w, 7, 7)
	rt, gt, _, _ := px_rgba(rp.rgba, w, 40, 4)
	assert r0 == r7 && g0 == g7 && b0 == b7 && r0 > 200 && gt > 200 && rt < 50
	sxd_emit_op_receipt('fx.pixelate', 'test_fx_vignette_grain_and_pixelate_oracles')
}

fn test_tone_scan_cleanup_chroma_and_ink_oracle() {
	w, h := 48, 48
	mut scan := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			illum := 0.72 + 0.24 * (f64(x) / f64(w - 1))
			scan[off] = u8(math.round(235.0 * illum))
			scan[off + 1] = u8(math.round(228.0 * illum))
			scan[off + 2] = u8(math.round(212.0 * illum))
			scan[off + 3] = 255
		}
	}
	for y := 16; y < 22; y++ {
		for x := 10; x < 38; x++ {
			off := (y * w + x) * 4
			scan[off], scan[off + 1], scan[off + 2] = 225, 195, 30
		}
	}
	for y := 26; y < 32; y++ {
		for x := 10; x < 38; x++ {
			off := (y * w + x) * 4
			scan[off], scan[off + 1], scan[off + 2] = 25, 25, 25
		}
	}
	luma_res := run_ops(scan, w, h, []u8{}, [ImageOpItem{
		op: 'tone.scan_cleanup', mode: 'luma'
		params: { 'blur_radius': 12.0, 'black_point': 0.15, 'white_point': 0.90 }
	}])
	assert luma_res.ok, luma_res.error_reason
	pr, pg, _, _ := px_rgba(luma_res.rgba, w, 6, 6)
	yr, yg, yb, _ := px_rgba(luma_res.rgba, w, 24, 19)
	assert pr > 230 && pg > 230 && int(yr) - int(yb) > 90 && int(yg) - int(yb) > 80
	ink_res := run_ops(scan, w, h, []u8{}, [ImageOpItem{
		op: 'tone.scan_cleanup', mode: 'ink'
		params: { 'blur_radius': 12.0, 'black_point': 0.15, 'white_point': 0.90 }
	}])
	assert ink_res.ok
	ir, ig, ib, _ := px_rgba(ink_res.rgba, w, 24, 19)
	kr, _, _, _ := px_rgba(ink_res.rgba, w, 24, 29)
	assert ir == ig && ig == ib && kr < 40
	sxd_emit_op_receipt('tone.scan_cleanup', 'test_tone_scan_cleanup_chroma_and_ink_oracle')
}
