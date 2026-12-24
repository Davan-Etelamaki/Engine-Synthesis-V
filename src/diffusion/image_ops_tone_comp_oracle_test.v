// Scope: Ruthless behavioral & visual-oracle tests for all tone.*, clean.*, comp.*, and style.* ops.
// Targets: execute_image_ops_batch covering every canonical tone (excl. tone.scan_cleanup), clean, comp, style op.
// Invariants: directional sign, color/hue preservation, neutral identity, strict mask scoping, alpha preservation.
// Roofline: host-side deterministic RGBA multi-color oracle suite (zero bare diff > 0 checks).
module diffusion

import math
import os

fn tco_finish_masked(orig []u8, out []u8, mask []u8, op_name string, test_name string) {
	tco_assert_zero_outside_mask(orig, out, mask, '${op_name} masked')
	tco_assert_alpha_preserved(orig, out, '${op_name} masked')
	tco_emit_op_receipt(op_name, test_name)
}

fn tco_emit_op_receipt(op_name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'image_ops_tone_comp.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|image_op|${op_name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

const tco_w = 60
const tco_h = 40

// Builds a 60x40 10-region multi-color RGBA fixture (5 cols x 2 rows of 12x20):
// Row 0: (0)Red, (1)Green, (2)Blue, (3)Yellow, (4)Pink
// Row 1: (0)Skin, (1)Mid-Gray, (2)White, (3)Black, (4)Transparent(a=0)
fn tco_make_multicolor_fixture() []u8 {
	colors := [
		[u8(210), u8(40), u8(40), u8(255)],
		[u8(40), u8(195), u8(50), u8(255)],
		[u8(45), u8(70), u8(215), u8(255)],
		[u8(225), u8(205), u8(40), u8(255)],
		[u8(225), u8(110), u8(165), u8(255)],
		[u8(215), u8(165), u8(130), u8(255)],
		[u8(128), u8(128), u8(128), u8(255)],
		[u8(248), u8(248), u8(248), u8(255)],
		[u8(12), u8(12), u8(12), u8(255)],
		[u8(180), u8(90), u8(200), u8(0)],
	]
	mut rgba := []u8{len: tco_w * tco_h * 4}
	for y := 0; y < tco_h; y++ {
		row := y / 20
		for x := 0; x < tco_w; x++ {
			c := colors[row * 5 + (x / 12)]
			off := (y * tco_w + x) * 4
			rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] = c[0], c[1], c[2], c[3]
		}
	}
	return rgba
}

fn tco_make_rect_mask(w int, h int, x0 int, y0 int, x1 int, y1 int) []u8 {
	mut m := []u8{len: w * h}
	for y := y0; y < y1; y++ {
		if y < 0 || y >= h { continue }
		for x := x0; x < x1; x++ {
			if x >= 0 && x < w { m[y * w + x] = 255 }
		}
	}
	return m
}

fn tco_std_mask() []u8 {
	return tco_make_rect_mask(tco_w, tco_h, 6, 6, 54, 34)
}

fn tco_block_avg(rgba []u8, col int, row int) (f64, f64, f64, f64) {
	x0 := col * 12 + 3
	x1 := col * 12 + 9
	y0 := row * 20 + 5
	y1 := row * 20 + 15
	mut sr, mut sg, mut sb, mut sa := 0.0, 0.0, 0.0, 0.0
	mut n := 0.0
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			off := (y * tco_w + x) * 4
			sr, sg, sb, sa = sr + f64(rgba[off]), sg + f64(rgba[off + 1]), sb + f64(rgba[off + 2]), sa + f64(rgba[off + 3])
			n += 1.0
		}
	}
	return sr / n, sg / n, sb / n, sa / n
}

fn tco_luma(r f64, g f64, b f64) f64 {
	return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn tco_chroma(r f64, g f64, b f64) f64 {
	mx := math.max(r, math.max(g, b))
	mn := math.min(r, math.min(g, b))
	return mx - mn
}

fn tco_hue_deg(r f64, g f64, b f64) f64 {
	mx := math.max(r, math.max(g, b))
	mn := math.min(r, math.min(g, b))
	d := mx - mn
	if d < 1e-6 {
		return 0.0
	}
	mut h := 0.0
	if mx == r {
		h = 60.0 * math.fmod((g - b) / d, 6.0)
	} else if mx == g {
		h = 60.0 * ((b - r) / d + 2.0)
	} else {
		h = 60.0 * ((r - g) / d + 4.0)
	}
	if h < 0.0 {
		h += 360.0
	}
	return h
}

fn tco_hue_dist_deg(a f64, b f64) f64 {
	d := math.abs(a - b)
	return if d > 180.0 { 360.0 - d } else { d }
}

fn tco_assert_zero_outside_mask(orig []u8, out []u8, mask []u8, label string) {
	assert orig.len == out.len, '${label}: len mismatch'
	mut changed := 0
	mut first_idx := -1
	for i := 0; i < mask.len; i++ {
		if mask[i] == 0 {
			off := i * 4
			if out[off] != orig[off] || out[off + 1] != orig[off + 1]
				|| out[off + 2] != orig[off + 2] || out[off + 3] != orig[off + 3] {
				if first_idx < 0 {
					first_idx = i
				}
				changed++
			}
		}
	}
	assert changed == 0, '${label}: ${changed} pixels changed outside mask (first idx=${first_idx}: orig=[${orig[first_idx * 4]},${orig[first_idx * 4 + 1]},${orig[first_idx * 4 + 2]},${orig[first_idx * 4 + 3]}] got=[${out[first_idx * 4]},${out[first_idx * 4 + 1]},${out[first_idx * 4 + 2]},${out[first_idx * 4 + 3]}])'
}

fn tco_assert_alpha_preserved(orig []u8, out []u8, label string) {
	assert orig.len == out.len, '${label}: len mismatch'
	mut bad := 0
	mut first_i := -1
	for i := 0; i < orig.len / 4; i++ {
		if out[i * 4 + 3] != orig[i * 4 + 3] {
			if first_i < 0 {
				first_i = i
			}
			bad++
		}
	}
	assert bad == 0, '${label}: alpha corrupted at ${bad} pixels (first idx=${first_i}: orig_a=${orig[first_i * 4 + 3]} got_a=${out[first_i * 4 + 3]})'
}

fn tco_run_one(rgba []u8, w int, h int, sel []u8, item ImageOpItem) ImageOpBatchResult {
	return execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      rgba
		width:     w
		height:    h
		selection: sel
		ops:       [item]
	})
}

fn tco_rect_variance(rgba []u8, w int, x0 int, y0 int, x1 int, y1 int) f64 {
	mut sum := 0.0
	mut sum_sq := 0.0
	mut n := 0.0
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			off := (y * w + x) * 4
			l := tco_luma(f64(rgba[off]), f64(rgba[off + 1]), f64(rgba[off + 2]))
			sum += l
			sum_sq += l * l
			n += 1.0
		}
	}
	mean := sum / n
	v := sum_sq / n - mean * mean
	return if v < 0.0 { 0.0 } else { v }
}

// 0. Schema completeness check (every tone/clean/comp/style op accounted for)
fn test_tco_schema_completeness() {
	covered := [
		'tone.levels', 'tone.curves', 'tone.balance', 'tone.white_balance', 'tone.hsl',
		'tone.shadow_highlight', 'tone.colorize', 'tone.gradient_map', 'tone.quantize',
		'tone.desaturate', 'tone.auto_balance', 'tone.scan_cleanup',
		'clean.content_aware_fill', 'clean.spot_heal', 'clean.kuwahara', 'clean.median',
		'clean.morph', 'clean.freq_heal', 'clean.preview_png',
		'comp.clarity', 'comp.dehaze', 'comp.flatten_shadows', 'comp.adaptive_threshold',
		'comp.freq_color_lock', 'comp.refine_mask', 'comp.over_linear', 'comp.pyramid_blend',
		'comp.gradient_clone',
		'style.set', 'style.clear',
	]
	for spec in canonical_image_op_schemas() {
		if spec.family in ['tone', 'clean', 'comp', 'style'] {
			assert spec.op in covered, 'uncovered canonical op in oracle suite: ${spec.op}'
		}
	}
}

// 1. TONE.* ORACLE TESTS (11 ops; tone.scan_cleanup in sel_xform_draw_oracle_test.v)
fn test_tco_tone_levels() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	// Identity
	id_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.levels'
		params: { 'in_black': 0.0, 'in_white': 1.0, 'gamma': 1.0, 'out_black': 0.0, 'out_white': 1.0 }
	})
	assert id_res.ok, id_res.error_reason
	assert id_res.rgba == src, 'tone.levels identity mutated pixels'

	// Gamma > 1 brightens midtones; gamma < 1 darkens midtones; hue preserved
	hi := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.levels', params: { 'gamma': 2.0 } })
	lo := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.levels', params: { 'gamma': 0.5 } })
	assert hi.ok && lo.ok
	tco_assert_alpha_preserved(src, hi.rgba, 'tone.levels gamma=2')
	tco_assert_alpha_preserved(src, lo.rgba, 'tone.levels gamma=0.5')
	gr0, gg0, gb0, _ := tco_block_avg(src, 1, 1)
	gr_hi, gg_hi, gb_hi, _ := tco_block_avg(hi.rgba, 1, 1)
	gr_lo, gg_lo, gb_lo, _ := tco_block_avg(lo.rgba, 1, 1)
	assert gr_hi > gr0 + 35.0 && gr_lo < gr0 - 35.0, 'tone.levels gamma sign failed: lo=${gr_lo} orig=${gr0} hi=${gr_hi}'
	assert math.abs(gr_hi - gg_hi) < 1.0 && math.abs(gg_hi - gb_hi) < 1.0, 'tone.levels tinted gray'
	assert math.abs(gr_lo - gg_lo) < 1.0 && math.abs(gg_lo - gb_lo) < 1.0, 'tone.levels tinted gray lo'

	// Output compression out_black=0.25, out_white=0.75
	comp := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.levels'
		params: { 'out_black': 0.25, 'out_white': 0.75 }
	})
	assert comp.ok
	wr, _, _, _ := tco_block_avg(comp.rgba, 2, 1)
	kr, _, _, _ := tco_block_avg(comp.rgba, 3, 1)
	assert wr < 200.0 && kr > 60.0, 'tone.levels out_black/out_white failed: black=${kr} white=${wr}'

	// Masked scoping
	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.levels', params: { 'gamma': 2.0 } })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.levels', 'test_tco_tone_levels')
}

fn test_tco_tone_curves() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	// Identity
	id_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.curves'
		points: [f32(0.0), 0.0, 1.0, 1.0]
	})
	assert id_res.ok, id_res.error_reason
	assert id_res.rgba == src, 'tone.curves identity mutated pixels'

	// Master lift & darken
	lift := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.curves'
		points: [f32(0.0), 0.0, 0.5, 0.78, 1.0, 1.0]
	})
	dark := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.curves'
		points: [f32(0.0), 0.0, 0.5, 0.22, 1.0, 1.0]
	})
	assert lift.ok && dark.ok
	tco_assert_alpha_preserved(src, lift.rgba, 'tone.curves lift')
	gl, _, _, _ := tco_block_avg(lift.rgba, 1, 1)
	gd, _, _, _ := tco_block_avg(dark.rgba, 1, 1)
	assert gl > 180.0 && gd < 70.0, 'tone.curves lift/darken failed: lift=${gl} dark=${gd}'

	// Per-channel RGB curves: boost R, drop B, leave G identity
	ch_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:      'tone.curves'
		curve_r: [f32(0.0), 0.0, 0.5, 0.8, 1.0, 1.0]
		curve_b: [f32(0.0), 0.0, 0.5, 0.2, 1.0, 1.0]
	})
	assert ch_res.ok
	cr, cg, cb, _ := tco_block_avg(ch_res.rgba, 1, 1)
	assert cr > 185.0 && math.abs(cg - 128.0) <= 1.0 && cb < 65.0, 'tone.curves per-channel failed: rgb=(${cr},${cg},${cb})'

	// Masked scoping
	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{
		op:     'tone.curves'
		points: [f32(0.0), 0.0, 0.5, 0.8, 1.0, 1.0]
	})
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.curves', 'test_tco_tone_curves')
}

fn test_tco_tone_balance() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	// Identity
	id_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.balance'
		params: { 'exposure': 0.0, 'brightness': 0.0, 'contrast': 0.0 }
	})
	assert id_res.ok && id_res.rgba == src, 'tone.balance identity mutated pixels'

	// Exposure +/-
	ep := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.balance', params: { 'exposure': 1.0 } })
	en := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.balance', params: { 'exposure': -1.0 } })
	assert ep.ok && en.ok
	g0, _, _, _ := tco_block_avg(src, 1, 1)
	gp, _, _, _ := tco_block_avg(ep.rgba, 1, 1)
	gn, _, _, _ := tco_block_avg(en.rgba, 1, 1)
	assert gp > g0 + 30.0 && gn < g0 - 30.0, 'tone.balance exposure sign failed: neg=${gn} orig=${g0} pos=${gp}'

	// Brightness +/-
	bp := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.balance', params: { 'brightness': 0.5 } })
	bn := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.balance', params: { 'brightness': -0.5 } })
	assert bp.ok && bn.ok
	gbp, _, _, _ := tco_block_avg(bp.rgba, 1, 1)
	gbn, _, _, _ := tco_block_avg(bn.rgba, 1, 1)
	assert gbp > g0 + 30.0 && gbn < g0 - 30.0, 'tone.balance brightness sign failed'

	// Contrast +/-
	cp := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.balance', params: { 'contrast': 0.6 } })
	cn := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.balance', params: { 'contrast': -0.6 } })
	assert cp.ok && cn.ok
	r0, g0c, b0c, _ := tco_block_avg(src, 0, 0)
	rp, gp2, bp2, _ := tco_block_avg(cp.rgba, 0, 0)
	rn, gn2, bn2, _ := tco_block_avg(cn.rgba, 0, 0)
	assert tco_chroma(rp, gp2, bp2) > tco_chroma(r0, g0c, b0c), 'tone.balance contrast+ should widen R-G'
	assert tco_chroma(rn, gn2, bn2) < tco_chroma(r0, g0c, b0c), 'tone.balance contrast- should narrow R-G'

	// 3-way RGB color balance
	cb := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.balance'
		params: { 'shadows_b': 0.8, 'midtones_r': 0.8, 'highlights_g': 0.8 }
	})
	assert cb.ok
	kr, _, kb, _ := tco_block_avg(cb.rgba, 3, 1)
	mr, mg, mb, _ := tco_block_avg(cb.rgba, 1, 1)
	assert kb > kr + 30.0, 'tone.balance shadows_b did not tint shadows blue'
	assert mr > mg + 30.0 && mr > mb + 30.0, 'tone.balance midtones_r did not tint midtones red'

	// Masked + alpha
	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.balance', params: { 'exposure': 1.0 } })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.balance', 'test_tco_tone_balance')
}

fn test_tco_tone_white_balance() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	// Identity
	id_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.white_balance'
		params: { 'temp': 0.0, 'tint': 0.0 }
	})
	assert id_res.ok && id_res.rgba == src, 'tone.white_balance identity mutated pixels'

	// Warm (temp > 0) raises R, lowers B; alias `temperature` matches `temp`
	warm := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.white_balance', params: { 'temp': 0.6 } })
	warm_alias := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.white_balance', params: { 'temperature': 0.6 } })
	cool := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.white_balance', params: { 'temp': -0.6 } })
	assert warm.ok && warm_alias.ok && cool.ok
	assert warm.rgba == warm_alias.rgba, 'tone.white_balance temperature alias diverged from temp'
	wr, wg, wb, _ := tco_block_avg(warm.rgba, 1, 1)
	cr, cg, cb, _ := tco_block_avg(cool.rgba, 1, 1)
	assert wr > wg + 20.0 && wb < wg - 20.0, 'tone.white_balance warm failed: rgb=(${wr},${wg},${wb})'
	assert cb > cg + 20.0 && cr < cg - 20.0, 'tone.white_balance cool failed: rgb=(${cr},${cg},${cb})'

	// Tint + (magenta) lowers G; tint - (green) raises G
	tp := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.white_balance', params: { 'tint': 0.6 } })
	tn := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.white_balance', params: { 'tint': -0.6 } })
	assert tp.ok && tn.ok
	tpr, tpg, tpb, _ := tco_block_avg(tp.rgba, 1, 1)
	tnr, tng, tnb, _ := tco_block_avg(tn.rgba, 1, 1)
	assert tpg < tpr - 20.0 && tpg < tpb - 20.0, 'tone.white_balance tint+ should shift magenta'
	assert tng > tnr + 20.0 && tng > tnb + 20.0, 'tone.white_balance tint- should shift green'

	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.white_balance', params: { 'temp': 0.6 } })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.white_balance', 'test_tco_tone_white_balance')
}

fn test_tco_tone_hsl() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	// Identity
	id_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.hsl'
		params: { 'hue': 0.0, 'saturation': 0.0, 'vibrance': 0.0, 'lightness': 0.0 }
	})
	assert id_res.ok && id_res.rgba == src, 'tone.hsl identity mutated pixels'

	// Saturation + increases chroma without flipping hue; gray remains gray
	sat_p := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.hsl', params: { 'saturation': 0.6 } })
	sat_n := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.hsl', params: { 'saturation': -1.0 } })
	assert sat_p.ok && sat_n.ok
	sr0, sg0, sb0, _ := tco_block_avg(src, 0, 1) // skin
	srp, sgp, sbp, _ := tco_block_avg(sat_p.rgba, 0, 1)
	assert tco_chroma(srp, sgp, sbp) > tco_chroma(sr0, sg0, sb0) + 15.0, 'tone.hsl sat+ did not boost skin chroma'
	assert tco_hue_dist_deg(tco_hue_deg(srp, sgp, sbp), tco_hue_deg(sr0, sg0, sb0)) < 5.0, 'tone.hsl sat+ flipped hue'
	gr_p, gg_p, gb_p, _ := tco_block_avg(sat_p.rgba, 1, 1)
	assert tco_chroma(gr_p, gg_p, gb_p) < 1.0, 'tone.hsl sat+ tinted neutral gray'
	rr_n, rg_n, rb_n, _ := tco_block_avg(sat_n.rgba, 0, 0)
	assert tco_chroma(rr_n, rg_n, rb_n) < 1.0, 'tone.hsl sat=-1 did not desaturate red'

	// Vibrance + boosts muted skin chroma more than already-saturated red
	vib := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.hsl', params: { 'vibrance': 0.8 } })
	assert vib.ok
	vsr, vsg, vsb, _ := tco_block_avg(vib.rgba, 0, 1)
	vrr, vrg, vrb, _ := tco_block_avg(vib.rgba, 0, 0)
	rr0, rg0, rb0, _ := tco_block_avg(src, 0, 0)
	skin_gain := tco_chroma(vsr, vsg, vsb) - tco_chroma(sr0, sg0, sb0)
	red_gain := tco_chroma(vrr, vrg, vrb) - tco_chroma(rr0, rg0, rb0)
	skin_rel := skin_gain / tco_chroma(sr0, sg0, sb0)
	red_rel := red_gain / tco_chroma(rr0, rg0, rb0)
	assert skin_gain > 10.0 && skin_rel > red_rel * 1.5, 'tone.hsl vibrance failed: skin_rel=${skin_rel} red_rel=${red_rel}'

	// Hue +120 rotates Red -> Green, Green -> Blue, Blue -> Red
	hue120 := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.hsl', params: { 'hue': 120.0 } })
	assert hue120.ok
	hr, hg, hb, _ := tco_block_avg(hue120.rgba, 0, 0) // was Red
	assert hg > hr + 80.0 && hg > hb + 80.0, 'tone.hsl hue+120 did not rotate red to green: rgb=(${hr},${hg},${hb})'

	// Lightness +/-
	lp := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.hsl', params: { 'lightness': 0.3 } })
	ln := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.hsl', params: { 'lightness': -0.3 } })
	assert lp.ok && ln.ok
	glp, _, _, _ := tco_block_avg(lp.rgba, 1, 1)
	gln, _, _, _ := tco_block_avg(ln.rgba, 1, 1)
	assert glp > 155.0 && gln < 100.0, 'tone.hsl lightness sign failed: +0.3=${glp} -0.3=${gln}'

	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.hsl', params: { 'hue': 120.0 } })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.hsl', 'test_tco_tone_hsl')
}

fn test_tco_tone_shadow_highlight() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	id_res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.shadow_highlight'
		params: { 'shadows': 0.0, 'highlights': 0.0 }
	})
	assert id_res.ok && id_res.rgba == src, 'tone.shadow_highlight identity mutated pixels'

	sh := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.shadow_highlight', params: { 'shadows': 0.8 } })
	hi := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.shadow_highlight', params: { 'highlights': -0.8 } })
	assert sh.ok && hi.ok
	k0, _, _, _ := tco_block_avg(src, 3, 1) // black (12)
	w0, _, _, _ := tco_block_avg(src, 2, 1) // white (248)
	k_sh, _, _, _ := tco_block_avg(sh.rgba, 3, 1)
	w_sh, _, _, _ := tco_block_avg(sh.rgba, 2, 1)
	k_hi, _, _, _ := tco_block_avg(hi.rgba, 3, 1)
	w_hi, _, _, _ := tco_block_avg(hi.rgba, 2, 1)
	assert (k_sh - k0) > 40.0 && (k_sh - k0) > math.abs(w_sh - w0) * 3.0, 'tone.shadow_highlight shadows lift failed'
	assert (w0 - w_hi) > 40.0 && (w0 - w_hi) > math.abs(k_hi - k0) * 3.0, 'tone.shadow_highlight highlights recovery failed'

	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.shadow_highlight', params: { 'shadows': 0.8 } })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.shadow_highlight', 'test_tco_tone_shadow_highlight')
}

fn test_tco_tone_colorize() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	red := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.colorize', params: { 'hue': 0.0, 'saturation': 0.8 } })
	grn := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.colorize', params: { 'hue': 120.0, 'saturation': 0.8 } })
	blu := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.colorize', params: { 'hue': 240.0, 'saturation': 0.8 } })
	mono := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.colorize', params: { 'hue': 180.0, 'saturation': 0.0 } })
	assert red.ok && grn.ok && blu.ok && mono.ok
	rr, rg, rb, _ := tco_block_avg(red.rgba, 1, 1)
	gr, gg, gb, _ := tco_block_avg(grn.rgba, 1, 1)
	br, bg, bb, _ := tco_block_avg(blu.rgba, 1, 1)
	mr, mg, mb, _ := tco_block_avg(mono.rgba, 0, 0)
	assert rr > rg + 80.0 && rr > rb + 80.0, 'tone.colorize hue=0 not red'
	assert gg > gr + 80.0 && gg > gb + 80.0, 'tone.colorize hue=120 not green'
	assert bb > br + 80.0 && bb > bg + 80.0, 'tone.colorize hue=240 not blue'
	assert tco_chroma(mr, mg, mb) < 1.0, 'tone.colorize sat=0 not monochrome'

	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.colorize', params: { 'hue': 240.0, 'saturation': 0.8 } })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.colorize', 'test_tco_tone_colorize')
}

fn test_tco_tone_gradient_map() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	// 2-color: black->blue, white->yellow
	gm2 := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'tone.gradient_map'
		color:  [f32(0), 0, 255, 255]!
		color2: [f32(255), 255, 0, 255]!
	})
	assert gm2.ok, gm2.error_reason
	kr, kg, kb, _ := tco_block_avg(gm2.rgba, 3, 1) // black
	wr, wg, wb, _ := tco_block_avg(gm2.rgba, 2, 1) // white
	assert kb > 200.0 && kr < 40.0 && kg < 40.0, 'tone.gradient_map dark->blue failed: (${kr},${kg},${kb})'
	assert wr > 220.0 && wg > 220.0 && wb < 40.0, 'tone.gradient_map white->yellow failed: (${wr},${wg},${wb})'

	// 3-stop: 0->blue, 0.5->green, 1.0->red
	gm3 := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:    'tone.gradient_map'
		stops: [f32(0.0), 0, 0, 255, 255, 0.5, 0, 255, 0, 255, 1.0, 255, 0, 0, 255]
	})
	assert gm3.ok
	gr, gg, gb, _ := tco_block_avg(gm3.rgba, 1, 1) // mid-gray
	assert gg > 220.0 && gr < 30.0 && gb < 30.0, 'tone.gradient_map mid->green failed: (${gr},${gg},${gb})'

	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{
		op:     'tone.gradient_map'
		color:  [f32(0), 0, 255, 255]!
		color2: [f32(255), 255, 0, 255]!
	})
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.gradient_map', 'test_tco_tone_gradient_map')
}

fn test_tco_tone_quantize() {
	mut grad := []u8{len: tco_w * tco_h * 4}
	for y := 0; y < tco_h; y++ {
		for x := 0; x < tco_w; x++ {
			v := u8((x * 255) / (tco_w - 1))
			off := (y * tco_w + x) * 4
			grad[off] = v
			grad[off + 1] = u8(255 - v)
			grad[off + 2] = u8(v / 2)
			grad[off + 3] = if y >= 32 { u8(0) } else { u8(255) }
		}
	}
	res := tco_run_one(grad, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.quantize', params: { 'levels': 4.0 } })
	assert res.ok, res.error_reason
	tco_assert_alpha_preserved(grad, res.rgba, 'tone.quantize')
	mut seen_r := map[u8]bool{}
	for i := 0; i < tco_w * tco_h; i++ {
		seen_r[res.rgba[i * 4]] = true
	}
	assert seen_r.len == 4, 'tone.quantize levels=4 expected 4 unique R values, got ${seen_r.len}'

	mask := tco_std_mask()
	mres := tco_run_one(grad, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.quantize', params: { 'levels': 3.0 } })
	assert mres.ok
	tco_finish_masked(grad, mres.rgba, mask, 'tone.quantize', 'test_tco_tone_quantize')
}

fn test_tco_tone_desaturate() {
	src := tco_make_multicolor_fixture()
	mask := tco_std_mask()

	modes := ['luma', 'luminance', 'average', 'avg', 'lightness']
	mut outs := map[string][]u8{}
	for mode in modes {
		res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.desaturate', mode: mode })
		assert res.ok, 'tone.desaturate mode=${mode} failed: ${res.error_reason}'
		tco_assert_alpha_preserved(src, res.rgba, 'tone.desaturate ${mode}')
		for i := 0; i < tco_w * tco_h; i++ {
			off := i * 4
			assert res.rgba[off] == res.rgba[off + 1] && res.rgba[off + 1] == res.rgba[off + 2], 'tone.desaturate ${mode} left non-gray pixel'
		}
		outs[mode] = res.rgba.clone()
	}
	assert outs['luma'] == outs['luminance'], 'luma != luminance'
	assert outs['average'] == outs['avg'], 'average != avg'

	// Analytical oracle on Red(210,40,40) vs Green(40,195,50):
	// luma(Red) ≈ 76.1, luma(Green) ≈ 151.6 -> green strictly brighter than red in luma mode
	lr, _, _, _ := tco_block_avg(outs['luma'], 0, 0)
	lg, _, _, _ := tco_block_avg(outs['luma'], 1, 0)
	assert math.abs(lr - 76.1) < 2.0 && math.abs(lg - 151.6) < 2.0 && lg > lr + 60.0, 'tone.desaturate luma oracle mismatch: R=${lr} G=${lg}'
	// average(Red) ≈ 96.7, lightness(Red) = 125.0
	ar, _, _, _ := tco_block_avg(outs['average'], 0, 0)
	lir, _, _, _ := tco_block_avg(outs['lightness'], 0, 0)
	assert math.abs(ar - 96.7) < 2.0, 'tone.desaturate average oracle mismatch: ${ar}'
	assert math.abs(lir - 125.0) < 2.0, 'tone.desaturate lightness oracle mismatch: ${lir}'

	mres := tco_run_one(src, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.desaturate', mode: 'luma' })
	assert mres.ok
	tco_finish_masked(src, mres.rgba, mask, 'tone.desaturate', 'test_tco_tone_desaturate')
}

fn test_tco_tone_auto_balance() {
	// Low-contrast multi-color fixture in [85..170]
	mut low := []u8{len: tco_w * tco_h * 4}
	for y := 0; y < tco_h; y++ {
		for x := 0; x < tco_w; x++ {
			off := (y * tco_w + x) * 4
			if x < 20 {
				low[off], low[off + 1], low[off + 2] = 90, 90, 90
			} else if x < 40 {
				low[off], low[off + 1], low[off + 2] = 155, 105, 105 // muted red
			} else {
				low[off], low[off + 1], low[off + 2] = 165, 165, 165
			}
			low[off + 3] = if y >= 34 { u8(0) } else { u8(255) }
		}
	}
	res := tco_run_one(low, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'tone.auto_balance' })
	assert res.ok, res.error_reason
	tco_assert_alpha_preserved(low, res.rgba, 'tone.auto_balance')
	dk := f64(res.rgba[(10 * tco_w + 10) * 4])
	lt := f64(res.rgba[(10 * tco_w + 50) * 4])
	assert dk < 15.0 && lt > 240.0, 'tone.auto_balance did not stretch range: dark=${dk} light=${lt}'
	// Color order preserved on muted red
	mr := f64(res.rgba[(10 * tco_w + 30) * 4])
	mg := f64(res.rgba[(10 * tco_w + 30) * 4 + 1])
	assert mr > mg + 50.0, 'tone.auto_balance broke red dominance'

	mask := tco_std_mask()
	mres := tco_run_one(low, tco_w, tco_h, mask, ImageOpItem{ op: 'tone.auto_balance' })
	assert mres.ok
	tco_finish_masked(low, mres.rgba, mask, 'tone.auto_balance', 'test_tco_tone_auto_balance')
}

// 2. CLEAN.* ORACLE TESTS (7 ops)
fn test_tco_clean_content_aware_fill() {
	// Uniform warm-tan background with a black hole in the center
	w, h := 48, 48
	mut clean := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			clean[off] = u8(190 + (x % 3) * 4)
			clean[off + 1] = u8(140 + (y % 3) * 4)
			clean[off + 2] = 90
			clean[off + 3] = if y < 6 { u8(0) } else { u8(255) }
		}
	}
	mut damaged := clean.clone()
	hole := tco_make_rect_mask(w, h, 20, 20, 28, 28)
	for i := 0; i < w * h; i++ {
		if hole[i] > 0 {
			damaged[i * 4], damaged[i * 4 + 1], damaged[i * 4 + 2] = 0, 0, 0
		}
	}
	// Fail-closed without selection
	no_sel := tco_run_one(damaged, w, h, []u8{}, ImageOpItem{ op: 'clean.content_aware_fill' })
	assert !no_sel.ok, 'clean.content_aware_fill should fail without selection'

	res := tco_run_one(damaged, w, h, hole, ImageOpItem{
		op:     'clean.content_aware_fill'
		params: { 'patch_size': 5.0, 'color_adapt': 1.0 }
	})
	assert res.ok, res.error_reason
	tco_assert_zero_outside_mask(damaged, res.rgba, hole, 'clean.content_aware_fill')
	tco_assert_alpha_preserved(damaged, res.rgba, 'clean.content_aware_fill')
	mut err_sum := 0.0
	mut cnt := 0.0
	for y := 20; y < 28; y++ {
		for x := 20; x < 28; x++ {
			off := (y * w + x) * 4
			err_sum += math.abs(f64(res.rgba[off]) - f64(clean[off])) +
				math.abs(f64(res.rgba[off + 1]) - f64(clean[off + 1])) +
				math.abs(f64(res.rgba[off + 2]) - f64(clean[off + 2]))
			cnt += 3.0
		}
	}
	mae := err_sum / cnt
	assert mae < 25.0, 'clean.content_aware_fill failed to reconstruct hole: MAE=${mae}'
	tco_emit_op_receipt('clean.content_aware_fill', 'test_tco_clean_content_aware_fill')
}

fn test_tco_clean_spot_heal() {
	w, h := 48, 48
	mut clean := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			clean[off] = 200
			clean[off + 1] = 150
			clean[off + 2] = 110
			clean[off + 3] = if y < 6 { u8(0) } else { u8(255) }
		}
	}
	mut damaged := clean.clone()
	spot := tco_make_rect_mask(w, h, 21, 21, 27, 27)
	for i := 0; i < w * h; i++ {
		if spot[i] > 0 {
			damaged[i * 4], damaged[i * 4 + 1], damaged[i * 4 + 2] = 15, 15, 15
		}
	}
	res := tco_run_one(damaged, w, h, spot, ImageOpItem{
		op:     'clean.spot_heal'
		params: { 'radius': 0.0, 'hardness': 1.0 }
	})
	assert res.ok, res.error_reason
	tco_assert_zero_outside_mask(damaged, res.rgba, spot, 'clean.spot_heal')
	tco_assert_alpha_preserved(damaged, res.rgba, 'clean.spot_heal')
	co := (24 * w + 24) * 4
	assert math.abs(f64(res.rgba[co]) - 200.0) < 20.0 && math.abs(f64(res.rgba[co + 1]) - 150.0) < 20.0, 'clean.spot_heal did not heal center: rgb=(${res.rgba[co]},${res.rgba[co + 1]},${res.rgba[co + 2]})'
	tco_emit_op_receipt('clean.spot_heal', 'test_tco_clean_spot_heal')
}

fn test_tco_clean_kuwahara() {
	w, h := 48, 48
	mut noisy := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			n := if ((x + y) & 1) == 0 { 18 } else { -18 }
			if x < 24 {
				noisy[off] = u8(190 + n)
				noisy[off + 1] = u8(60 + n)
				noisy[off + 2] = u8(60 + n)
			} else {
				noisy[off] = u8(50 + n)
				noisy[off + 1] = u8(70 + n)
				noisy[off + 2] = u8(200 + n)
			}
			noisy[off + 3] = if x >= 36 && y >= 36 { u8(0) } else { u8(255) }
		}
	}
	res := tco_run_one(noisy, w, h, []u8{}, ImageOpItem{ op: 'clean.kuwahara', params: { 'radius': 2.0 } })
	assert res.ok, res.error_reason
	var_before := tco_rect_variance(noisy, w, 4, 4, 20, 30)
	var_after := tco_rect_variance(res.rgba, w, 4, 4, 20, 30)
	assert var_after < var_before * 0.5, 'clean.kuwahara did not smooth flat noisy region: before=${var_before} after=${var_after}'
	// Step edge preserved: left stays red, right stays blue
	lo := (18 * w + 12) * 4
	ro := (18 * w + 36) * 4
	assert res.rgba[lo] > res.rgba[lo + 2] + 80 && res.rgba[ro + 2] > res.rgba[ro] + 80, 'clean.kuwahara destroyed color regions'

	mask := tco_make_rect_mask(w, h, 8, 8, 40, 32)
	mres := tco_run_one(noisy, w, h, mask, ImageOpItem{ op: 'clean.kuwahara', params: { 'radius': 2.0 } })
	assert mres.ok
	tco_assert_zero_outside_mask(noisy, mres.rgba, mask, 'clean.kuwahara masked')
	// Alpha preservation across transparent/opaque boundary (row 35->36)
	tco_assert_alpha_preserved(noisy, res.rgba, 'clean.kuwahara alpha')
	tco_emit_op_receipt('clean.kuwahara', 'test_tco_clean_kuwahara')
}

fn test_tco_clean_median() {
	src := tco_make_multicolor_fixture()
	mut sp := src.clone()
	// Inject salt-and-pepper impulses inside opaque blocks
	impulses := [[6, 10], [18, 10], [30, 10], [42, 10], [18, 28], [30, 28]]
	for idx, pt in impulses {
		off := (pt[1] * tco_w + pt[0]) * 4
		v := if idx % 2 == 0 { u8(255) } else { u8(0) }
		sp[off], sp[off + 1], sp[off + 2] = v, v, v
	}
	res := tco_run_one(sp, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'clean.median', params: { 'radius': 1.0 } })
	assert res.ok, res.error_reason
	for pt in impulses {
		off := (pt[1] * tco_w + pt[0]) * 4
		assert math.abs(int(res.rgba[off]) - int(src[off])) <= 2
			&& math.abs(int(res.rgba[off + 1]) - int(src[off + 1])) <= 2
			&& math.abs(int(res.rgba[off + 2]) - int(src[off + 2])) <= 2, 'clean.median failed to remove impulse at (${pt[0]},${pt[1]})'
	}
	mask := tco_std_mask()
	mres := tco_run_one(sp, tco_w, tco_h, mask, ImageOpItem{ op: 'clean.median', params: { 'radius': 1.0 } })
	assert mres.ok
	tco_assert_zero_outside_mask(sp, mres.rgba, mask, 'clean.median masked')
	// Alpha preservation across transparent block boundary
	tco_assert_alpha_preserved(sp, res.rgba, 'clean.median alpha')
	tco_emit_op_receipt('clean.median', 'test_tco_clean_median')
}

fn test_tco_clean_morph() {
	w, h := 48, 48
	// Dark background with bright 10x10 square + 1px bright speckle + 1px dark pinhole
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			in_sq := x >= 16 && x < 26 && y >= 16 && y < 26
			v := if in_sq { u8(220) } else { u8(20) }
			img[off], img[off + 1], img[off + 2] = v, v, v
			img[off + 3] = if y >= 38 { u8(0) } else { u8(255) }
		}
	}
	// 1px bright speckle at (8,8) and 1px dark pinhole at (21,21)
	img[(8 * w + 8) * 4], img[(8 * w + 8) * 4 + 1], img[(8 * w + 8) * 4 + 2] = 240, 240, 240
	img[(21 * w + 21) * 4], img[(21 * w + 21) * 4 + 1], img[(21 * w + 21) * 4 + 2] = 10, 10, 10

	erode := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'clean.morph', mode: 'erode', params: { 'radius': 1.0 } })
	dilate := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'clean.morph', mode: 'dilate', params: { 'radius': 1.0 } })
	open_r := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'clean.morph', mode: 'open', params: { 'radius': 1.0 } })
	close_r := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'clean.morph', mode: 'close', params: { 'radius': 1.0 } })
	assert erode.ok && dilate.ok && open_r.ok && close_r.ok
	// Erode shrinks border of bright square (16,16) -> dark; dilate expands (15,15) -> bright
	assert erode.rgba[(16 * w + 16) * 4] < 40, 'clean.morph erode did not shrink bright square'
	assert dilate.rgba[(15 * w + 15) * 4] > 200, 'clean.morph dilate did not expand bright square'
	// Open removes bright speckle at (8,8) while keeping square center (18,18)
	assert open_r.rgba[(8 * w + 8) * 4] < 40 && open_r.rgba[(18 * w + 18) * 4] > 200, 'clean.morph open failed'
	// Close fills dark pinhole at (21,21) while keeping dark bg (4,4)
	assert close_r.rgba[(21 * w + 21) * 4] > 200 && close_r.rgba[(4 * w + 4) * 4] < 40, 'clean.morph close failed'

	// Blur modes: gaussian, lindeberg, box reduce high-frequency checkerboard variance
	mut chk := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			v := if ((x + y) & 1) == 0 { u8(220) } else { u8(40) }
			chk[off], chk[off + 1], chk[off + 2] = v, u8(120), u8(60)
			chk[off + 3] = if y >= 38 { u8(0) } else { u8(255) }
		}
	}
	v0 := tco_rect_variance(chk, w, 4, 4, 34, 34)
	mut morph_alpha_bugs := []string{}
	for bmode in ['gaussian', 'lindeberg', 'box'] {
		bres := tco_run_one(chk, w, h, []u8{}, ImageOpItem{ op: 'clean.morph', mode: bmode, params: { 'sigma': 2.0, 'radius': 2.0 } })
		assert bres.ok, 'clean.morph ${bmode} failed'
		vb := tco_rect_variance(bres.rgba, w, 4, 4, 34, 34)
		assert vb < v0 * 0.25, 'clean.morph ${bmode} did not reduce variance: ${vb} vs ${v0}'
		mut bad := 0
		for i := 0; i < w * h; i++ {
			if bres.rgba[i * 4 + 3] != chk[i * 4 + 3] {
				bad++
			}
		}
		if bad > 0 {
			morph_alpha_bugs << '${bmode}:${bad}px'
		}
	}
	for mmode, mres_full in { 'erode': erode.rgba, 'dilate': dilate.rgba, 'open': open_r.rgba, 'close': close_r.rgba } {
		mut bad := 0
		for i := 0; i < w * h; i++ {
			if mres_full[i * 4 + 3] != img[i * 4 + 3] {
				bad++
			}
		}
		if bad > 0 {
			morph_alpha_bugs << '${mmode}:${bad}px'
		}
	}

	mask := tco_make_rect_mask(w, h, 10, 10, 36, 34)
	mres := tco_run_one(img, w, h, mask, ImageOpItem{ op: 'clean.morph', mode: 'dilate', params: { 'radius': 2.0 } })
	assert mres.ok
	tco_assert_zero_outside_mask(img, mres.rgba, mask, 'clean.morph masked')
	assert morph_alpha_bugs.len == 0, 'clean.morph alpha corrupted in modes: ${morph_alpha_bugs.join(", ")}'
	tco_emit_op_receipt('clean.morph', 'test_tco_clean_morph')
}

fn test_tco_clean_freq_heal() {
	w, h := 64, 64
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			if x < 32 {
				// Source side: blue with strong high-freq stripes
				s := if (x & 1) == 0 { 35 } else { -35 }
				img[off] = u8(60 + s)
				img[off + 1] = u8(80 + s)
				img[off + 2] = u8(200 + s)
			} else {
				// Dest side: smooth red
				img[off] = 200
				img[off + 1] = 70
				img[off + 2] = 60
			}
			img[off + 3] = if y >= 56 { u8(0) } else { u8(255) }
		}
	}
	// Identity at opacity=0
	id_res := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'clean.freq_heal'
		params: { 'src_x': 0.25, 'src_y': 0.5, 'dst_x': 0.75, 'dst_y': 0.5, 'radius': 10.0, 'opacity': 0.0 }
	})
	assert id_res.ok && id_res.rgba == img, 'clean.freq_heal opacity=0 mutated pixels'

	res := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'clean.freq_heal'
		params: { 'src_x': 0.25, 'src_y': 0.5, 'dst_x': 0.75, 'dst_y': 0.5, 'radius': 10.0, 'blur_radius': 4.0, 'opacity': 1.0 }
	})
	assert res.ok, res.error_reason
	tco_assert_alpha_preserved(img, res.rgba, 'clean.freq_heal')
	// Destination keeps red low-freq color AND gains stripe texture variance
	var_before := tco_rect_variance(img, w, 44, 28, 52, 36)
	var_after := tco_rect_variance(res.rgba, w, 44, 28, 52, 36)
	assert var_after > var_before + 100.0, 'clean.freq_heal did not transfer texture: before=${var_before} after=${var_after}'
	co := (32 * w + 48) * 4
	assert res.rgba[co] > res.rgba[co + 2] + 60, 'clean.freq_heal lost dest red low-freq color: rgb=(${res.rgba[co]},${res.rgba[co + 1]},${res.rgba[co + 2]})'

	mask := tco_make_rect_mask(w, h, 42, 26, 54, 38)
	mres := tco_run_one(img, w, h, mask, ImageOpItem{
		op:     'clean.freq_heal'
		params: { 'src_x': 0.25, 'src_y': 0.5, 'dst_x': 0.75, 'dst_y': 0.5, 'radius': 12.0, 'opacity': 1.0 }
	})
	assert mres.ok
	tco_finish_masked(img, mres.rgba, mask, 'clean.freq_heal', 'test_tco_clean_freq_heal')
}

fn test_tco_clean_preview_png() {
	src := tco_make_multicolor_fixture()
	res := tco_run_one(src, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'clean.preview_png'
		params: { 'max_side': 32.0 }
	})
	assert res.ok, res.error_reason
	assert res.rgba == src, 'clean.preview_png must preserve rgba buffer'
	tco_emit_op_receipt('clean.preview_png', 'test_tco_clean_preview_png')
}

// 3. COMP.* ORACLE TESTS (9 ops)
fn test_tco_comp_clarity() {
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
	id_res := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'comp.clarity', params: { 'amount': 0.0 } })
	assert id_res.ok && id_res.rgba == img, 'comp.clarity amount=0 mutated pixels'

	pos := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'comp.clarity', params: { 'amount': 0.9, 'radius': 4.0 } })
	neg := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'comp.clarity', params: { 'amount': -0.9, 'radius': 4.0 } })
	assert pos.ok && neg.ok
	tco_assert_alpha_preserved(img, pos.rgba, 'comp.clarity+')
	orig_step := int(img[(20 * w + 24) * 4]) - int(img[(20 * w + 23) * 4])
	pos_step := int(pos.rgba[(20 * w + 24) * 4]) - int(pos.rgba[(20 * w + 23) * 4])
	neg_step := int(neg.rgba[(20 * w + 24) * 4]) - int(neg.rgba[(20 * w + 23) * 4])
	assert pos_step > orig_step + 15 && neg_step < orig_step - 15, 'comp.clarity sign failed: neg=${neg_step} orig=${orig_step} pos=${pos_step}'

	mask := tco_make_rect_mask(w, h, 16, 10, 32, 34)
	mres := tco_run_one(img, w, h, mask, ImageOpItem{ op: 'comp.clarity', params: { 'amount': 0.9, 'radius': 4.0 } })
	assert mres.ok
	tco_finish_masked(img, mres.rgba, mask, 'comp.clarity', 'test_tco_comp_clarity')
}

fn test_tco_comp_dehaze() {
	src := tco_make_multicolor_fixture()
	// Create synthetic hazy image: blend 50% toward bright airlight (235, 235, 235)
	mut hazy := src.clone()
	for i := 0; i < tco_w * tco_h; i++ {
		off := i * 4
		hazy[off] = u8((int(src[off]) + 235) / 2)
		hazy[off + 1] = u8((int(src[off + 1]) + 235) / 2)
		hazy[off + 2] = u8((int(src[off + 2]) + 235) / 2)
	}
	id_res := tco_run_one(hazy, tco_w, tco_h, []u8{}, ImageOpItem{ op: 'comp.dehaze', params: { 'strength': 0.0 } })
	assert id_res.ok && id_res.rgba == hazy, 'comp.dehaze strength=0 mutated pixels'

	res := tco_run_one(hazy, tco_w, tco_h, []u8{}, ImageOpItem{
		op:     'comp.dehaze'
		params: { 'strength': 0.85, 'patch_radius': 3.0, 't0': 0.1 }
	})
	assert res.ok, res.error_reason
	tco_assert_alpha_preserved(hazy, res.rgba, 'comp.dehaze')
	// Dehaze restores chroma on Red and darkens hazy Black
	hr, hg, hb, _ := tco_block_avg(hazy, 0, 0)
	dr, dg, db, _ := tco_block_avg(res.rgba, 0, 0)
	hk, _, _, _ := tco_block_avg(hazy, 3, 1)
	dk, _, _, _ := tco_block_avg(res.rgba, 3, 1)
	assert tco_chroma(dr, dg, db) > tco_chroma(hr, hg, hb) + 20.0, 'comp.dehaze did not restore red chroma'
	assert dk < hk - 30.0, 'comp.dehaze did not deepen hazy darks: before=${hk} after=${dk}'

	mask := tco_std_mask()
	mres := tco_run_one(hazy, tco_w, tco_h, mask, ImageOpItem{ op: 'comp.dehaze', params: { 'strength': 0.85, 'patch_radius': 3.0 } })
	assert mres.ok
	tco_finish_masked(hazy, mres.rgba, mask, 'comp.dehaze', 'test_tco_comp_dehaze')
}

fn test_tco_comp_flatten_shadows() {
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
	res := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.flatten_shadows'
		params: { 'win_size': 15.0, 'black_clip': 0.0, 'white_clip': 1.0 }
	})
	assert res.ok, res.error_reason
	tco_assert_alpha_preserved(img, res.rgba, 'comp.flatten_shadows')
	orig_diff := math.abs(f64(img[(20 * w + 42) * 4]) - f64(img[(20 * w + 6) * 4]))
	flat_diff := math.abs(f64(res.rgba[(20 * w + 42) * 4]) - f64(res.rgba[(20 * w + 6) * 4]))
	assert flat_diff < orig_diff * 0.25, 'comp.flatten_shadows did not flatten gradient: orig=${orig_diff} flat=${flat_diff}'

	mask := tco_make_rect_mask(w, h, 8, 8, 40, 36)
	mres := tco_run_one(img, w, h, mask, ImageOpItem{ op: 'comp.flatten_shadows', params: { 'win_size': 15.0 } })
	assert mres.ok
	tco_finish_masked(img, mres.rgba, mask, 'comp.flatten_shadows', 'test_tco_comp_flatten_shadows')
}

fn test_tco_comp_adaptive_threshold() {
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
	res := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: { 'win_size': 15.0, 'k': 0.15 }
	})
	inv := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: { 'win_size': 15.0, 'k': 0.15 }
		invert: true
	})
	vmode := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'comp.adaptive_threshold'
		params: { 'win_size': 15.0, 'k': 0.2, 'variance_mode': 1.0 }
	})
	assert res.ok && inv.ok && vmode.ok
	tco_assert_alpha_preserved(img, res.rgba, 'comp.adaptive_threshold')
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

	mask := tco_make_rect_mask(w, h, 12, 8, 36, 38)
	mres := tco_run_one(img, w, h, mask, ImageOpItem{ op: 'comp.adaptive_threshold', params: { 'win_size': 15.0, 'k': 0.15 } })
	assert mres.ok
	tco_finish_masked(img, mres.rgba, mask, 'comp.adaptive_threshold', 'test_tco_comp_adaptive_threshold')
}

fn test_tco_comp_freq_color_lock() {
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
	id_res := tco_run_one(detail, w, h, []u8{}, ImageOpItem{
		op:     'comp.freq_color_lock'
		mask_b: ref_blue
		params: { 'levels': 3.0, 'strength': 0.0 }
	})
	assert id_res.ok && id_res.rgba == detail, 'comp.freq_color_lock strength=0 mutated pixels'

	res := tco_run_one(detail, w, h, []u8{}, ImageOpItem{
		op:     'comp.freq_color_lock'
		mask_b: ref_blue
		params: { 'levels': 3.0, 'strength': 1.0 }
	})
	assert res.ok, res.error_reason
	tco_assert_alpha_preserved(detail, res.rgba, 'comp.freq_color_lock')
	// Low-freq color shifted to blue while high-freq stripes preserved
	co := (20 * w + 24) * 4
	assert res.rgba[co + 2] > res.rgba[co] + 80, 'comp.freq_color_lock did not transfer blue color'
	v_after := tco_rect_variance(res.rgba, w, 10, 10, 38, 34)
	assert v_after > 100.0, 'comp.freq_color_lock destroyed high-freq detail: var=${v_after}'

	mask := tco_make_rect_mask(w, h, 10, 10, 38, 34)
	mres := tco_run_one(detail, w, h, mask, ImageOpItem{
		op:     'comp.freq_color_lock'
		mask_b: ref_blue
		params: { 'levels': 3.0, 'strength': 1.0 }
	})
	assert mres.ok
	tco_finish_masked(detail, mres.rgba, mask, 'comp.freq_color_lock', 'test_tco_comp_freq_color_lock')
}

fn test_tco_comp_refine_mask() {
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
	rough := tco_make_rect_mask(w, h, 12, 12, 36, 36)
	for mode in ['guided', 'grabcut', 'geodesic'] {
		res := tco_run_one(img, w, h, rough, ImageOpItem{
			op:     'comp.refine_mask'
			mode:   mode
			params: { 'radius': 4.0, 'eps': 0.001, 'iters': 2.0, 'feather_px': 4.0 }
		})
		assert res.ok, 'comp.refine_mask mode=${mode} failed: ${res.error_reason}'
		assert res.rgba == img, 'comp.refine_mask ${mode} must NOT mutate rgba'
		assert res.selection.len == w * h
		assert res.selection[24 * w + 24] > 180, 'comp.refine_mask ${mode} lost foreground center'
		assert res.selection[2 * w + 2] < 60, 'comp.refine_mask ${mode} leaked into far background'
	}
	tco_emit_op_receipt('comp.refine_mask', 'test_tco_comp_refine_mask')
}

fn test_tco_comp_over_linear() {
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
	res := tco_run_one(fg, w, h, []u8{}, ImageOpItem{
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

	mask := tco_make_rect_mask(w, h, 10, 8, 28, 24)
	mres := tco_run_one(fg, w, h, mask, ImageOpItem{ op: 'comp.over_linear', color2: [f32(0), 0, 255, 255]! })
	assert mres.ok
	tco_assert_zero_outside_mask(fg, mres.rgba, mask, 'comp.over_linear masked')
	tco_emit_op_receipt('comp.over_linear', 'test_tco_comp_over_linear')
}

fn test_tco_comp_pyramid_blend() {
	w, h := 48, 48
	mut red := []u8{len: w * h * 4}
	mut blu := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		red[i * 4], red[i * 4 + 1], red[i * 4 + 2], red[i * 4 + 3] = 220, 40, 40, 255
		blu[i * 4], blu[i * 4 + 1], blu[i * 4 + 2], blu[i * 4 + 3] = 40, 60, 220, 255
	}
	left_mask := tco_make_rect_mask(w, h, 0, 0, 24, h)
	res := tco_run_one(red, w, h, left_mask, ImageOpItem{
		op:     'comp.pyramid_blend'
		mask_b: blu
		params: { 'levels': 3.0 }
	})
	assert res.ok, res.error_reason
	lo := (24 * w + 4) * 4
	mo := (24 * w + 24) * 4
	ro := (24 * w + 43) * 4
	assert res.rgba[lo] > 190 && res.rgba[lo + 2] < 70, 'comp.pyramid_blend left not red'
	assert res.rgba[ro + 2] > 190 && res.rgba[ro] < 70, 'comp.pyramid_blend right not blue'
	assert res.rgba[mo] > 70 && res.rgba[mo + 2] > 70, 'comp.pyramid_blend seam not blended'
	tco_assert_alpha_preserved(red, res.rgba, 'comp.pyramid_blend')
	tco_emit_op_receipt('comp.pyramid_blend', 'test_tco_comp_pyramid_blend')
}

fn test_tco_comp_gradient_clone() {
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
	sel := tco_make_rect_mask(w, h, 14, 14, 34, 34)
	res := tco_run_one(src, w, h, sel, ImageOpItem{
		op:     'comp.gradient_clone'
		mask_b: dst
		params: { 'mixed_gradient': 0.0, 'coarse_iters': 100.0, 'fine_iters': 150.0 }
	})
	assert res.ok, res.error_reason
	// Outside mask stays destination green
	tco_assert_zero_outside_mask(dst, res.rgba, sel, 'comp.gradient_clone outside')
	// Inside mask near border adapts to green dst, while center dot remains brighter than ring
	ring := (16 * w + 24) * 4
	ctr := (24 * w + 24) * 4
	assert res.rgba[ring + 1] > res.rgba[ring] + 60, 'comp.gradient_clone did not adapt boundary to green dst'
	assert res.rgba[ctr] > res.rgba[ring] + 60, 'comp.gradient_clone lost source center feature'
	tco_assert_alpha_preserved(dst, res.rgba, 'comp.gradient_clone')
	tco_emit_op_receipt('comp.gradient_clone', 'test_tco_comp_gradient_clone')
}

// 4. STYLE.* ORACLE TESTS (style.set all 3 modes + style.clear schema/fail-closed)
fn test_tco_style_set_and_clear() {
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
	id_ds := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'drop_shadow'
		color:  [f32(0), 0, 0, 255]!
		params: { 'offset_x': 4.0, 'offset_y': 4.0, 'radius': 2.0, 'opacity': 0.0 }
	})
	assert id_ds.ok && id_ds.rgba == img, 'style.set drop_shadow opacity=0 mutated pixels'

	// drop_shadow: bottom-right (33,33) gains dark shadow alpha; top-left (14,14) stays transparent; interior unchanged
	ds := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'drop_shadow'
		color:  [f32(0), 0, 0, 255]!
		params: { 'offset_x': 4.0, 'offset_y': 4.0, 'radius': 2.0, 'opacity': 0.8 }
	})
	assert ds.ok, ds.error_reason
	br := (33 * w + 33) * 4
	tl := (14 * w + 14) * 4
	ctr := (24 * w + 24) * 4
	assert ds.rgba[ctr] == 210 && ds.rgba[ctr + 1] == 40 && ds.rgba[ctr + 2] == 40 && ds.rgba[ctr + 3] == 255, 'drop_shadow corrupted opaque center'
	assert ds.rgba[br + 3] > 80 && ds.rgba[br] < 20, 'drop_shadow missing at bottom-right: (${ds.rgba[br]},${ds.rgba[br + 3]})'
	assert ds.rgba[tl + 3] == 0, 'drop_shadow leaked to top-left: a=${ds.rgba[tl + 3]}'

	// outer_glow: all 4 sides around square gain golden glow; interior unchanged
	og := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'outer_glow'
		color:  [f32(255), 220, 0, 255]!
		params: { 'radius': 3.0, 'opacity': 0.9 }
	})
	assert og.ok, og.error_reason
	for pt in [[15, 24], [32, 24], [24, 15], [24, 32]] {
		o := (pt[1] * w + pt[0]) * 4
		assert og.rgba[o + 3] > 30 && og.rgba[o] > 200 && og.rgba[o + 1] > 180 && og.rgba[o + 2] < 20, 'outer_glow missing at (${pt[0]},${pt[1]})'
	}
	assert og.rgba[ctr] == 210 && og.rgba[ctr + 3] == 255, 'outer_glow corrupted opaque center'

	// stroke: 2px cyan border around square; far pixel (2,2) stays transparent
	st := tco_run_one(img, w, h, []u8{}, ImageOpItem{
		op:     'style.set'
		mode:   'stroke'
		color:  [f32(0), 255, 255, 255]!
		params: { 'radius': 2.0, 'opacity': 1.0 }
	})
	assert st.ok, st.error_reason
	edge := (15 * w + 24) * 4
	far := (2 * w + 2) * 4
	assert st.rgba[edge + 3] == 255 && st.rgba[edge] == 0 && st.rgba[edge + 1] == 255 && st.rgba[edge + 2] == 255, 'stroke missing cyan border'
	assert st.rgba[far + 3] == 0, 'stroke leaked to far pixel'
	assert st.rgba[ctr] == 210 && st.rgba[ctr + 3] == 255, 'stroke corrupted opaque center'

	// Masked scoping on style.set
	mask := tco_make_rect_mask(w, h, 24, 10, 44, 44)
	mst := tco_run_one(img, w, h, mask, ImageOpItem{
		op:     'style.set'
		mode:   'stroke'
		color:  [f32(0), 255, 255, 255]!
		params: { 'radius': 2.0, 'opacity': 1.0 }
	})
	assert mst.ok
	tco_assert_zero_outside_mask(img, mst.rgba, mask, 'style.set stroke masked')

	// style.clear: client_only in schema, fails closed on server batch executor
	assert !is_canonical_server_op('style.clear') && is_canonical_editor_op('style.clear')
	clr := tco_run_one(img, w, h, []u8{}, ImageOpItem{ op: 'style.clear' })
	assert !clr.ok, 'style.clear should fail closed in server batch executor'
	tco_emit_op_receipt('style.set', 'test_tco_style_set_and_clear')
}
