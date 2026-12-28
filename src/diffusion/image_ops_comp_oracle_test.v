// Scope: Ruthless behavioral & visual-oracle tests for all comp.* and style.* image ops.
// Targets: execute_image_ops_batch covering every canonical comp.* op plus style.set/style.clear.
// Invariants: directional sign, color/hue preservation, neutral identity, strict mask scoping, alpha preservation.
// Roofline: host-side deterministic RGBA multi-color oracle suite (zero bare diff > 0 checks).
module diffusion

import math
import os

const tcoc_w = 60
const tcoc_h = 40

fn tcoc_emit_op_receipt(op_name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'image_ops_comp.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|image_op|${op_name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn tcoc_finish_masked(orig []u8, out []u8, mask []u8, op_name string, test_name string) {
	tcoc_assert_zero_outside_mask(orig, out, mask, '${op_name} masked')
	tcoc_assert_alpha_preserved(orig, out, '${op_name} masked')
	tcoc_emit_op_receipt(op_name, test_name)
}

fn tcoc_make_multicolor_fixture() []u8 {
	colors := [
		[u8(210), 40, 40, 255],
		[u8(40), 195, 50, 255],
		[u8(45), 70, 215, 255],
		[u8(225), 205, 40, 255],
		[u8(225), 110, 165, 255],
		[u8(215), 165, 130, 255],
		[u8(128), 128, 128, 255],
		[u8(248), 248, 248, 255],
		[u8(12), 12, 12, 255],
		[u8(180), 90, 200, 0],
	]
	mut rgba := []u8{len: tcoc_w * tcoc_h * 4}
	for y := 0; y < tcoc_h; y++ {
		row := y / 20
		for x := 0; x < tcoc_w; x++ {
			c := colors[row * 5 + (x / 12)]
			off := (y * tcoc_w + x) * 4
			rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] = c[0], c[1], c[2], c[3]
		}
	}
	return rgba
}

fn tcoc_make_rect_mask(w int, h int, x0 int, y0 int, x1 int, y1 int) []u8 {
	mut m := []u8{len: w * h}
	for y := y0; y < y1; y++ {
		if y < 0 || y >= h {
			continue
		}
		for x := x0; x < x1; x++ {
			if x >= 0 && x < w {
				m[y * w + x] = 255
			}
		}
	}
	return m
}

fn tcoc_std_mask() []u8 {
	return tcoc_make_rect_mask(tcoc_w, tcoc_h, 6, 6, 54, 34)
}

fn tcoc_block_avg(rgba []u8, col int, row int) (f64, f64, f64, f64) {
	mut sr, mut sg, mut sb, mut sa, mut n := 0.0, 0.0, 0.0, 0.0, 0.0
	for y := row * 20 + 5; y < row * 20 + 15; y++ {
		for x := col * 12 + 3; x < col * 12 + 9; x++ {
			off := (y * tcoc_w + x) * 4
			sr, sg, sb, sa = sr + f64(rgba[off]), sg + f64(rgba[off + 1]), sb + f64(rgba[off + 2]), sa + f64(rgba[off + 3])
			n += 1.0
		}
	}
	return sr / n, sg / n, sb / n, sa / n
}

fn tcoc_chroma(r f64, g f64, b f64) f64 {
	return math.max(r, math.max(g, b)) - math.min(r, math.min(g, b))
}

fn tcoc_assert_zero_outside_mask(orig []u8, out []u8, mask []u8, label string) {
	assert orig.len == out.len, '${label}: len mismatch'
	for i := 0; i < mask.len; i++ {
		if mask[i] == 0 {
			off := i * 4
			assert out[off] == orig[off] && out[off + 1] == orig[off + 1]
				&& out[off + 2] == orig[off + 2] && out[off + 3] == orig[off + 3], '${label}: mutated outside mask at ${i}'
		}
	}
}

fn tcoc_assert_alpha_preserved(orig []u8, out []u8, label string) {
	assert orig.len == out.len, '${label}: len mismatch'
	for i := 0; i < orig.len / 4; i++ {
		assert out[i * 4 + 3] == orig[i * 4 + 3], '${label}: alpha corrupted at ${i}'
	}
}

fn tcoc_run_one(rgba []u8, w int, h int, sel []u8, item ImageOpItem) ImageOpBatchResult {
	return execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      rgba
		width:     w
		height:    h
		selection: sel
		ops:       [item]
	})
}

fn tcoc_rect_variance(rgba []u8, w int, x0 int, y0 int, x1 int, y1 int) f64 {
	mut sum, mut sum_sq, mut n := 0.0, 0.0, 0.0
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			off := (y * w + x) * 4
			l := 0.2126 * f64(rgba[off]) + 0.7152 * f64(rgba[off + 1]) + 0.0722 * f64(rgba[off + 2])
			sum += l
			sum_sq += l * l
			n += 1.0
		}
	}
	mean := sum / n
	v := sum_sq / n - mean * mean
	return if v < 0.0 { 0.0 } else { v }
}

// 3. COMP.* ORACLE TESTS (9 ops)
fn test_tcoc_comp_clarity() {
	w, h := 48, 48
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			v := if x < 24 { u8(95) } else { u8(160) }
			img[off], img[off + 1], img[off + 2] = v, v, v
			img[off + 3] = if y >= 40 { u8(0) } else { u8(255) }
		}
	}
	id_res := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.clarity'
		params: {
			'amount': 0.0
		}
	})
	assert id_res.ok && id_res.rgba == img, 'comp.clarity amount=0 mutated pixels'

	pos := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.clarity'
		params: {
			'amount': 0.9
			'radius': 4.0
		}
	})
	neg := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.clarity'
		params: {
			'amount': -0.9
			'radius': 4.0
		}
	})
	assert pos.ok && neg.ok
	tcoc_assert_alpha_preserved(img, pos.rgba, 'comp.clarity+')
	orig_step := int(img[(20 * w + 24) * 4]) - int(img[(20 * w + 23) * 4])
	pos_step := int(pos.rgba[(20 * w + 24) * 4]) - int(pos.rgba[(20 * w + 23) * 4])
	neg_step := int(neg.rgba[(20 * w + 24) * 4]) - int(neg.rgba[(20 * w + 23) * 4])
	assert pos_step > orig_step + 15 && neg_step < orig_step - 15, 'comp.clarity sign failed: neg=${neg_step} orig=${orig_step} pos=${pos_step}'

	mask := tcoc_make_rect_mask(w, h, 16, 10, 32, 34)
	mres := tcoc_run_one(img, w, h, mask, ImageOpItem{
		op:     'comp.clarity'
		params: {
			'amount': 0.9
			'radius': 4.0
		}
	})
	assert mres.ok
	tcoc_finish_masked(img, mres.rgba, mask, 'comp.clarity', 'test_tcoc_comp_clarity')
}

fn test_tcoc_comp_dehaze() {
	src := tcoc_make_multicolor_fixture()
	// Create synthetic hazy image: blend 50% toward bright airlight (235, 235, 235)
	mut hazy := src.clone()
	for i := 0; i < tcoc_w * tcoc_h; i++ {
		off := i * 4
		hazy[off] = u8((int(src[off]) + 235) / 2)
		hazy[off + 1] = u8((int(src[off + 1]) + 235) / 2)
		hazy[off + 2] = u8((int(src[off + 2]) + 235) / 2)
	}
	id_res := tcoc_run_one(hazy, tcoc_w, tcoc_h, []u8{}, ImageOpItem{
		op:     'comp.dehaze'
		params: {
			'strength': 0.0
		}
	})
	assert id_res.ok && id_res.rgba == hazy, 'comp.dehaze strength=0 mutated pixels'

	res := tcoc_run_one(hazy, tcoc_w, tcoc_h, []u8{}, ImageOpItem{
		op:     'comp.dehaze'
		params: {
			'strength':     0.85
			'patch_radius': 3.0
			't0':           0.1
		}
	})
	assert res.ok, res.error_reason
	tcoc_assert_alpha_preserved(hazy, res.rgba, 'comp.dehaze')
	// Dehaze restores chroma on Red and darkens hazy Black
	hr, hg, hb, _ := tcoc_block_avg(hazy, 0, 0)
	dr, dg, db, _ := tcoc_block_avg(res.rgba, 0, 0)
	hk, _, _, _ := tcoc_block_avg(hazy, 3, 1)
	dk, _, _, _ := tcoc_block_avg(res.rgba, 3, 1)
	assert tcoc_chroma(dr, dg, db) > tcoc_chroma(hr, hg, hb) + 20.0, 'comp.dehaze did not restore red chroma'
	assert dk < hk - 30.0, 'comp.dehaze did not deepen hazy darks: before=${hk} after=${dk}'

	mask := tcoc_std_mask()
	mres := tcoc_run_one(hazy, tcoc_w, tcoc_h, mask, ImageOpItem{
		op:     'comp.dehaze'
		params: {
			'strength':     0.85
			'patch_radius': 3.0
		}
	})
	assert mres.ok
	tcoc_finish_masked(hazy, mres.rgba, mask, 'comp.dehaze', 'test_tcoc_comp_dehaze')
}

fn test_tcoc_comp_flatten_shadows() {
	w, h := 48, 48
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			// Left side shaded (0.45x), right side lit (1.0x)
			illum := 0.45 + 0.55 * (f64(x) / f64(w - 1))
			v := u8(math.round(200.0 * illum))
			img[off], img[off + 1], img[off + 2] = v, v, v
			img[off + 3] = if y >= 40 { u8(0) } else { u8(255) }
		}
	}
	res := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.flatten_shadows'
		params: {
			'win_size':   15.0
			'black_clip': 0.0
			'white_clip': 1.0
		}
	})
	assert res.ok, res.error_reason
	tcoc_assert_alpha_preserved(img, res.rgba, 'comp.flatten_shadows')
	orig_diff := math.abs(f64(img[(20 * w + 42) * 4]) - f64(img[(20 * w + 6) * 4]))
	flat_diff := math.abs(f64(res.rgba[(20 * w + 42) * 4]) - f64(res.rgba[(20 * w + 6) * 4]))
	assert flat_diff < orig_diff * 0.25, 'comp.flatten_shadows did not flatten gradient: orig=${orig_diff} flat=${flat_diff}'

	mask := tcoc_make_rect_mask(w, h, 8, 8, 40, 36)
	mres := tcoc_run_one(img, w, h, mask, ImageOpItem{
		op:     'comp.flatten_shadows'
		params: {
			'win_size': 15.0
		}
	})
	assert mres.ok
	tcoc_finish_masked(img, mres.rgba, mask, 'comp.flatten_shadows', 'test_tcoc_comp_flatten_shadows')
}

fn test_tcoc_comp_adaptive_threshold() {
	w, h := 48, 48
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			is_bar := x >= 20 && x < 24 && y >= 10 && y < 36
			v := if is_bar { u8(30) } else { u8(210) }
			img[off], img[off + 1], img[off + 2] = v, v, v
			img[off + 3] = if y >= 42 { u8(0) } else { u8(255) }
		}
	}
	res := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: {
			'win_size': 15.0
			'k':        0.15
		}
	})
	inv := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: {
			'win_size': 15.0
			'k':        0.15
		}
		invert: true
	})
	vmode := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: {
			'win_size':      15.0
			'k':             0.2
			'variance_mode': 1.0
		}
	})
	assert res.ok && inv.ok && vmode.ok
	tcoc_assert_alpha_preserved(img, res.rgba, 'comp.adaptive_threshold')
	// Strictly binary {0, 255}
	for i := 0; i < w * h; i++ {
		v := res.rgba[i * 4]
		assert (v == 0 || v == 255) && res.rgba[i * 4 + 1] == v && res.rgba[i * 4 + 2] == v, 'comp.adaptive_threshold non-binary pixel'
	}
	bar_off := (22 * w + 22) * 4
	bg_off := (22 * w + 8) * 4
	assert res.rgba[bar_off] == 0 && res.rgba[bg_off] == 255, 'comp.adaptive_threshold polarity wrong'
	assert inv.rgba[bar_off] == 255 && inv.rgba[bg_off] == 0, 'comp.adaptive_threshold invert polarity wrong'
	assert vmode.rgba[bar_off] == 0 && vmode.rgba[bg_off] == 255, 'comp.adaptive_threshold variance_mode polarity wrong'

	mask := tcoc_make_rect_mask(w, h, 12, 8, 36, 38)
	mres := tcoc_run_one(img, w, h, mask, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: {
			'win_size': 15.0
			'k':        0.15
		}
	})
	assert mres.ok
	tcoc_finish_masked(img, mres.rgba, mask, 'comp.adaptive_threshold', 'test_tcoc_comp_adaptive_threshold')
}

fn test_tcoc_comp_freq_color_lock() {
	w, h := 48, 48
	mut detail := []u8{len: w * h * 4}
	mut ref_blue := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			s := if (x & 1) == 0 { 30 } else { -30 }
			detail[off] = u8(190 + s)
			detail[off + 1] = u8(70 + s)
			detail[off + 2] = u8(60 + s)
			detail[off + 3] = if y >= 40 { u8(0) } else { u8(255) }
			ref_blue[off], ref_blue[off + 1], ref_blue[off + 2], ref_blue[off + 3] = 50, 80, 210, 255
		}
	}
	// Identity at strength=0
	id_res := tcoc_run_one(detail, w, h, []u8{}, ImageOpItem{
		op:     'comp.freq_color_lock'
		mask_b: ref_blue
		params: {
			'levels':   3.0
			'strength': 0.0
		}
	})
	assert id_res.ok && id_res.rgba == detail, 'comp.freq_color_lock strength=0 mutated pixels'

	res := tcoc_run_one(detail, w, h, []u8{}, ImageOpItem{
		op:     'comp.freq_color_lock'
		mask_b: ref_blue
		params: {
			'levels':   3.0
			'strength': 1.0
		}
	})
	assert res.ok, res.error_reason
	tcoc_assert_alpha_preserved(detail, res.rgba, 'comp.freq_color_lock')
	// Low-freq color shifted to blue while high-freq stripes preserved
	co := (20 * w + 24) * 4
	assert res.rgba[co + 2] > res.rgba[co] + 80, 'comp.freq_color_lock did not transfer blue color'
	v_after := tcoc_rect_variance(res.rgba, w, 10, 10, 38, 34)
	assert v_after > 100.0, 'comp.freq_color_lock destroyed high-freq detail: var=${v_after}'

	mask := tcoc_make_rect_mask(w, h, 10, 10, 38, 34)
	mres := tcoc_run_one(detail, w, h, mask, ImageOpItem{
		op:     'comp.freq_color_lock'
		mask_b: ref_blue
		params: {
			'levels':   3.0
			'strength': 1.0
		}
	})
	assert mres.ok
	tcoc_finish_masked(detail, mres.rgba, mask, 'comp.freq_color_lock', 'test_tcoc_comp_freq_color_lock')
}

fn test_tcoc_comp_refine_mask() {
	w, h := 48, 48
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			in_fg := x >= 14 && x < 34 && y >= 14 && y < 34
			if in_fg {
				img[off], img[off + 1], img[off + 2], img[off + 3] = 220, 45, 45, 255
			} else {
				img[off], img[off + 1], img[off + 2], img[off + 3] = 25, 45, 190, 255
			}
		}
	}
	rough := tcoc_make_rect_mask(w, h, 12, 12, 36, 36)
	for mode in ['guided', 'grabcut', 'geodesic'] {
		res := tcoc_run_one(img, w, h, rough, ImageOpItem{
			op:     'comp.refine_mask'
			mode:   mode
			params: {
				'radius':     4.0
				'eps':        0.001
				'iters':      2.0
				'feather_px': 4.0
			}
		})
		assert res.ok, 'comp.refine_mask mode=${mode} failed: ${res.error_reason}'
		assert res.rgba == img, 'comp.refine_mask ${mode} must NOT mutate rgba'
		assert res.selection.len == w * h
		assert res.selection[24 * w + 24] > 180, 'comp.refine_mask ${mode} lost foreground center'
		assert res.selection[2 * w + 2] < 60, 'comp.refine_mask ${mode} leaked into far background'
	}
	tcoc_emit_op_receipt('comp.refine_mask', 'test_tcoc_comp_refine_mask')
}

fn test_tcoc_comp_over_linear() {
	w, h := 32, 32
	mut fg := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			if x < 10 {
				fg[off], fg[off + 1], fg[off + 2], fg[off + 3] = 220, 30, 30, 255 // opaque red
			} else if x < 22 {
				fg[off], fg[off + 1], fg[off + 2], fg[off + 3] = 220, 30, 30, 128 // 50% red
			} else {
				fg[off], fg[off + 1], fg[off + 2], fg[off + 3] = 220, 30, 30, 0 // transparent
			}
		}
	}
	// Composite over solid blue via color2
	res := tcoc_run_one(fg, w, h, []u8{}, ImageOpItem{
		op:     'comp.over_linear'
		color2: [f32(0), 0, 255, 255]!
	})
	assert res.ok, res.error_reason
	// Opaque left stays red; transparent right becomes blue; mid blends both in linear light
	lo := (16 * w + 5) * 4
	mo := (16 * w + 16) * 4
	ro := (16 * w + 27) * 4
	assert res.rgba[lo] >= 218 && res.rgba[lo + 2] <= 32 && res.rgba[lo + 3] == 255, 'comp.over_linear opaque fg corrupted'
	assert res.rgba[ro] == 0 && res.rgba[ro + 2] == 255 && res.rgba[ro + 3] == 255, 'comp.over_linear transparent fg did not show bg'
	assert res.rgba[mo] > 120 && res.rgba[mo + 2] > 150 && res.rgba[mo + 3] == 255, 'comp.over_linear semi-transparent blend wrong: (${res.rgba[mo]},${res.rgba[mo + 1]},${res.rgba[mo + 2]},${res.rgba[mo + 3]})'

	mask := tcoc_make_rect_mask(w, h, 10, 8, 28, 24)
	mres := tcoc_run_one(fg, w, h, mask, ImageOpItem{
		op:     'comp.over_linear'
		color2: [
			f32(0),
			0,
			255,
			255,
		]!
	})
	assert mres.ok
	tcoc_assert_zero_outside_mask(fg, mres.rgba, mask, 'comp.over_linear masked')
	tcoc_emit_op_receipt('comp.over_linear', 'test_tcoc_comp_over_linear')
}

fn test_tcoc_comp_pyramid_blend() {
	w, h := 48, 48
	mut red := []u8{len: w * h * 4}
	mut blu := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		red[i * 4], red[i * 4 + 1], red[i * 4 + 2], red[i * 4 + 3] = 220, 40, 40, 255
		blu[i * 4], blu[i * 4 + 1], blu[i * 4 + 2], blu[i * 4 + 3] = 40, 60, 220, 255
	}
	left_mask := tcoc_make_rect_mask(w, h, 0, 0, 24, h)
	res := tcoc_run_one(red, w, h, left_mask, ImageOpItem{
		op:     'comp.pyramid_blend'
		mask_b: blu
		params: {
			'levels': 3.0
		}
	})
	assert res.ok, res.error_reason
	lo := (24 * w + 4) * 4
	mo := (24 * w + 24) * 4
	ro := (24 * w + 43) * 4
	assert res.rgba[lo] > 190 && res.rgba[lo + 2] < 70, 'comp.pyramid_blend left not red'
	assert res.rgba[ro + 2] > 190 && res.rgba[ro] < 70, 'comp.pyramid_blend right not blue'
	assert res.rgba[mo] > 70 && res.rgba[mo + 2] > 70, 'comp.pyramid_blend seam not blended'
	tcoc_assert_alpha_preserved(red, res.rgba, 'comp.pyramid_blend')
	tcoc_emit_op_receipt('comp.pyramid_blend', 'test_tcoc_comp_pyramid_blend')
}

fn test_tcoc_comp_gradient_clone() {
	w, h := 48, 48
	mut src := []u8{len: w * h * 4}
	mut dst := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			// Source: dark red with a bright inner dot at (24,24)
			in_dot := (x - 24) * (x - 24) + (y - 24) * (y - 24) <= 9
			src[off] = if in_dot { u8(240) } else { u8(120) }
			src[off + 1] = if in_dot { u8(240) } else { u8(60) }
			src[off + 2] = if in_dot { u8(240) } else { u8(60) }
			src[off + 3] = 255
			// Destination: green field
			dst[off], dst[off + 1], dst[off + 2], dst[off + 3] = 50, 170, 60, 255
		}
	}
	sel := tcoc_make_rect_mask(w, h, 14, 14, 34, 34)
	res := tcoc_run_one(src, w, h, sel, ImageOpItem{
		op:     'comp.gradient_clone'
		mask_b: dst
		params: {
			'mixed_gradient': 0.0
			'coarse_iters':   100.0
			'fine_iters':     150.0
		}
	})
	assert res.ok, res.error_reason
	// Outside mask stays destination green
	tcoc_assert_zero_outside_mask(dst, res.rgba, sel, 'comp.gradient_clone outside')
	// Inside mask near border adapts to green dst, while center dot remains brighter than ring
	ring := (16 * w + 24) * 4
	ctr := (24 * w + 24) * 4
	assert res.rgba[ring + 1] > res.rgba[ring] + 60, 'comp.gradient_clone did not adapt boundary to green dst'
	assert res.rgba[ctr] > res.rgba[ring] + 60, 'comp.gradient_clone lost source center feature'
	tcoc_assert_alpha_preserved(dst, res.rgba, 'comp.gradient_clone')
	tcoc_emit_op_receipt('comp.gradient_clone', 'test_tcoc_comp_gradient_clone')
}

// 4. STYLE.* ORACLE TESTS (style.set all 3 modes + style.clear schema/fail-closed)
fn test_tcoc_style_set_and_clear() {
	w, h := 48, 48
	// Opaque red square in [16..32, 16..32] on transparent canvas
	mut img := []u8{len: w * h * 4}
	for y := 16; y < 32; y++ {
		for x := 16; x < 32; x++ {
			off := (y * w + x) * 4
			img[off], img[off + 1], img[off + 2], img[off + 3] = 210, 40, 40, 255
		}
	}

	// Identity opacity=0 for drop_shadow & outer_glow
	id_ds := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'drop_shadow'
		color:  [f32(0), 0, 0, 255]!
		params: {
			'offset_x': 4.0
			'offset_y': 4.0
			'radius':   2.0
			'opacity':  0.0
		}
	})
	assert id_ds.ok && id_ds.rgba == img, 'style.set drop_shadow opacity=0 mutated pixels'

	// drop_shadow: bottom-right (33,33) gains dark shadow alpha; top-left (14,14) stays transparent; interior unchanged
	ds := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'drop_shadow'
		color:  [f32(0), 0, 0, 255]!
		params: {
			'offset_x': 4.0
			'offset_y': 4.0
			'radius':   2.0
			'opacity':  0.8
		}
	})
	assert ds.ok, ds.error_reason
	br := (33 * w + 33) * 4
	tl := (14 * w + 14) * 4
	ctr := (24 * w + 24) * 4
	assert ds.rgba[ctr] == 210 && ds.rgba[ctr + 1] == 40 && ds.rgba[ctr + 2] == 40 && ds.rgba[ctr + 3] == 255, 'drop_shadow corrupted opaque center'
	assert ds.rgba[br + 3] > 80 && ds.rgba[br] < 20, 'drop_shadow missing at bottom-right: (${ds.rgba[br]},${ds.rgba[br + 3]})'
	assert ds.rgba[tl + 3] == 0, 'drop_shadow leaked to top-left: a=${ds.rgba[tl + 3]}'

	// outer_glow: all 4 sides around square gain golden glow; interior unchanged
	og := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'outer_glow'
		color:  [f32(255), 220, 0, 255]!
		params: {
			'radius':  3.0
			'opacity': 0.9
		}
	})
	assert og.ok, og.error_reason
	for pt in [[15, 24], [32, 24], [24, 15], [24, 32]] {
		o := (pt[1] * w + pt[0]) * 4
		assert og.rgba[o + 3] > 30 && og.rgba[o] > 200 && og.rgba[o + 1] > 180 && og.rgba[o + 2] < 20, 'outer_glow missing at (${pt[0]},${pt[1]})'
	}
	assert og.rgba[ctr] == 210 && og.rgba[ctr + 3] == 255, 'outer_glow corrupted opaque center'

	// stroke: 2px cyan border around square; far pixel (2,2) stays transparent
	st := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'stroke'
		color:  [f32(0), 255, 255, 255]!
		params: {
			'radius':  2.0
			'opacity': 1.0
		}
	})
	assert st.ok, st.error_reason
	edge := (15 * w + 24) * 4
	far := (2 * w + 2) * 4
	assert st.rgba[edge + 3] == 255 && st.rgba[edge] == 0 && st.rgba[edge + 1] == 255 && st.rgba[edge + 2] == 255, 'stroke missing cyan border'
	assert st.rgba[far + 3] == 0, 'stroke leaked to far pixel'
	assert st.rgba[ctr] == 210 && st.rgba[ctr + 3] == 255, 'stroke corrupted opaque center'

	// Masked scoping on style.set
	mask := tcoc_make_rect_mask(w, h, 24, 10, 44, 44)
	mst := tcoc_run_one(img, w, h, mask, ImageOpItem{
		op:     'style.set'
		mode:   'stroke'
		color:  [f32(0), 255, 255, 255]!
		params: {
			'radius':  2.0
			'opacity': 1.0
		}
	})
	assert mst.ok
	tcoc_assert_zero_outside_mask(img, mst.rgba, mask, 'style.set stroke masked')

	// style.clear: client_only in schema, fails closed on server batch executor
	assert !is_canonical_server_op('style.clear') && is_canonical_editor_op('style.clear')
	clr := tcoc_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'style.clear' })
	assert !clr.ok, 'style.clear should fail closed in server batch executor'
	tcoc_emit_op_receipt('style.set', 'test_tcoc_style_set_and_clear')
}
