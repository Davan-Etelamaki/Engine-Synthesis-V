// Hierarchical push-pull spot healing, frequency-separated healing, premultiplied
// alpha-weighted bilinear resampling, non-degrading liquify fields, and 4x4 bicubic
// Bezier mesh warping with +0.6px anti-seam triangle overlap.
module diffusion

import math

// 1. Premultiplied alpha-weighted bilinear resampling (zero dark halos at alpha edges)

// sample_rgba_premul_bilinear samples src at floating-point pixel coordinates (px, py)
// by weighting the 4 bilinear taps by their source alpha and un-premultiplying RGB by
// the total alpha weight, preventing dark fringes along transparent edges.
pub fn sample_rgba_premul_bilinear(src []u8, w int, h int, px_in f64, py_in f64) [4]u8 {
	if w <= 0 || h <= 0 || src.len < w * h * 4 {
		return [4]u8{}
	}
	if px_in < -0.5 || py_in < -0.5 || px_in > f64(w) - 0.5 || py_in > f64(h) - 0.5 {
		return [4]u8{}
	}
	px := clamp_f64(px_in, 0.0, f64(w - 1))
	py := clamp_f64(py_in, 0.0, f64(h - 1))
	x0 := int(math.floor(px))
	y0 := int(math.floor(py))
	x1 := if x0 + 1 < w { x0 + 1 } else { w - 1 }
	y1 := if y0 + 1 < h { y0 + 1 } else { h - 1 }
	ax := px - f64(x0)
	ay := py - f64(y0)
	i00 := (y0 * w + x0) * 4
	i10 := (y0 * w + x1) * 4
	i01 := (y1 * w + x0) * 4
	i11 := (y1 * w + x1) * 4
	w00 := (1.0 - ax) * (1.0 - ay) * f64(src[i00 + 3])
	w10 := ax * (1.0 - ay) * f64(src[i10 + 3])
	w01 := (1.0 - ax) * ay * f64(src[i01 + 3])
	w11 := ax * ay * f64(src[i11 + 3])
	a := w00 + w10 + w01 + w11
	if a <= 1e-6 {
		return [4]u8{}
	}
	inv_a := 1.0 / a
	r := (f64(src[i00]) * w00 + f64(src[i10]) * w10 + f64(src[i01]) * w01 + f64(src[i11]) * w11) * inv_a
	g := (f64(src[i00 + 1]) * w00 + f64(src[i10 + 1]) * w10 + f64(src[i01 + 1]) * w01 +
		f64(src[i11 + 1]) * w11) * inv_a
	b := (f64(src[i00 + 2]) * w00 + f64(src[i10 + 2]) * w10 + f64(src[i01 + 2]) * w01 +
		f64(src[i11 + 2]) * w11) * inv_a
	return [clamp_u8_val(r), clamp_u8_val(g), clamp_u8_val(b), clamp_u8_val(a)]!
}

// resize_rgba_premul_bilinear resizes an RGBA image using premultiplied alpha-weighted
// bilinear resampling so transparent edges never pick up dark RGB bleed.
pub fn resize_rgba_premul_bilinear(src []u8, sw int, sh int, dw int, dh int) ![]u8 {
	if sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || src.len != sw * sh * 4 {
		return error('resize_rgba_premul_bilinear: invalid dims ${sw}x${sh} -> ${dw}x${dh}')
	}
	if sw == dw && sh == dh {
		return src.clone()
	}
	mut out := []u8{len: dw * dh * 4}
	sx := f64(sw) / f64(dw)
	sy := f64(sh) / f64(dh)
	for y := 0; y < dh; y++ {
		fy := (f64(y) + 0.5) * sy - 0.5
		for x := 0; x < dw; x++ {
			fx := (f64(x) + 0.5) * sx - 0.5
			c := sample_rgba_premul_bilinear(src, sw, sh, fx, fy)
			o := (y * dw + x) * 4
			out[o] = c[0]
			out[o + 1] = c[1]
			out[o + 2] = c[2]
			out[o + 3] = c[3]
		}
	}
	return out
}

// 2. Separable premultiplied Gaussian approximation + Push-Pull + Jacobi + Texture Transfer

fn synth_box1_rgba(src []f32, mut dst []f32, w int, h int, r int, horiz bool) {
	n := if horiz { w } else { h }
	m := if horiz { h } else { w }
	stride := if horiz { 4 } else { w * 4 }
	line := if horiz { w * 4 } else { 4 }
	norm := f32(1.0) / f32(2 * r + 1)
	for j := 0; j < m; j++ {
		base := j * line
		for c := 0; c < 4; c++ {
			mut s := f32(0.0)
			for k := -r; k <= r; k++ {
				ck := mask_clamp_int(k, 0, n - 1)
				s += src[base + ck * stride + c]
			}
			for k := 0; k < n; k++ {
				dst[base + k * stride + c] = s * norm
				add_k := mask_clamp_int(k + r + 1, 0, n - 1)
				sub_k := mask_clamp_int(k - r, 0, n - 1)
				s += src[base + add_k * stride + c] - src[base + sub_k * stride + c]
			}
		}
	}
}

fn synth_blur_rgba_f32(rgba []u8, w int, h int, radius int) []f32 {
	r := if radius < 1 { 1 } else { radius }
	mut a := []f32{len: w * h * 4}
	mut b := []f32{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		o := i * 4
		al := f32(rgba[o + 3]) / f32(255.0)
		a[o] = f32(rgba[o]) * al
		a[o + 1] = f32(rgba[o + 1]) * al
		a[o + 2] = f32(rgba[o + 2]) * al
		a[o + 3] = f32(rgba[o + 3])
	}
	for _ in 0 .. 2 {
		synth_box1_rgba(a, mut b, w, h, r, true)
		synth_box1_rgba(b, mut a, w, h, r, false)
	}
	for i := 0; i < w * h; i++ {
		o := i * 4
		al := a[o + 3] / f32(255.0)
		if al > f32(1e-6) {
			inv := f32(1.0) / al
			a[o] *= inv
			a[o + 1] *= inv
			a[o + 2] *= inv
		}
	}
	return a
}

// Recursive hierarchical push-pull harmonic fill on premultiplied RGBA floats + known weight.
fn synth_push_pull(mut v []f32, k []f32, w int, h int) {
	if w <= 1 && h <= 1 {
		return
	}
	w2 := (w + 1) >> 1
	h2 := (h + 1) >> 1
	mut cv := []f32{len: w2 * h2 * 4}
	mut ck := []f32{len: w2 * h2}
	for y := 0; y < h; y++ {
		cy := y >> 1
		for x := 0; x < w; x++ {
			p := y * w + x
			kk := k[p]
			if kk <= f32(0.0) {
				continue
			}
			q := cy * w2 + (x >> 1)
			ck[q] += kk
			po := p * 4
			qo := q * 4
			cv[qo] += v[po] * kk
			cv[qo + 1] += v[po + 1] * kk
			cv[qo + 2] += v[po + 2] * kk
			cv[qo + 3] += v[po + 3] * kk
		}
	}
	for q := 0; q < w2 * h2; q++ {
		if ck[q] > f32(0.0) {
			inv := f32(1.0) / ck[q]
			qo := q * 4
			cv[qo] *= inv
			cv[qo + 1] *= inv
			cv[qo + 2] *= inv
			cv[qo + 3] *= inv
		}
		if ck[q] > f32(1.0) {
			ck[q] = f32(1.0)
		}
	}
	synth_push_pull(mut cv, ck, w2, h2)
	for y := 0; y < h; y++ {
		fy := clamp_f32((f32(y) + f32(0.5)) * f32(0.5) - f32(0.5), f32(0.0), f32(h2 - 1))
		y0 := int(math.floor(f64(fy)))
		y1 := if y0 + 1 < h2 { y0 + 1 } else { h2 - 1 }
		ty := fy - f32(y0)
		for x := 0; x < w; x++ {
			p := y * w + x
			kk := k[p]
			if kk >= f32(1.0) {
				continue
			}
			fx := clamp_f32((f32(x) + f32(0.5)) * f32(0.5) - f32(0.5), f32(0.0), f32(w2 - 1))
			x0 := int(math.floor(f64(fx)))
			x1 := if x0 + 1 < w2 { x0 + 1 } else { w2 - 1 }
			tx := fx - f32(x0)
			po := p * 4
			inv_kk := f32(1.0) - kk
			i00 := (y0 * w2 + x0) * 4
			i10 := (y0 * w2 + x1) * 4
			i01 := (y1 * w2 + x0) * 4
			i11 := (y1 * w2 + x1) * 4
			for c := 0; c < 4; c++ {
				top := cv[i00 + c] * (f32(1.0) - tx) + cv[i10 + c] * tx
				bot := cv[i01 + c] * (f32(1.0) - tx) + cv[i11 + c] * tx
				v[po + c] = v[po + c] * kk + (top * (f32(1.0) - ty) + bot * ty) * inv_kk
			}
		}
	}
}

// spot_heal_push_pull_rgba fills hole pixels via hierarchical push-pull pyramid interpolation,
// 24 iterations of Jacobi Laplace smoothing over hole pixels, and directional high-frequency
// texture transfer from the cleanest cardinal neighbor patch.
pub fn spot_heal_push_pull_rgba(rgba []u8, hole []u8, w int, h int) ![]u8 {
	if w <= 0 || h <= 0 || rgba.len != w * h * 4 || hole.len != w * h {
		return error('spot_heal_push_pull_rgba: invalid dims or buffer lengths')
	}
	n := w * h
	mut v := []f32{len: n * 4}
	mut k := []f32{len: n}
	mut x1 := w
	mut y1 := h
	mut x2 := -1
	mut y2 := -1
	mut hole_idx := []int{cap: n / 4}
	for p := 0; p < n; p++ {
		po := p * 4
		al := f32(rgba[po + 3]) / f32(255.0)
		v[po] = f32(rgba[po]) * al
		v[po + 1] = f32(rgba[po + 1]) * al
		v[po + 2] = f32(rgba[po + 2]) * al
		v[po + 3] = f32(rgba[po + 3])
		if hole[p] != 0 {
			x := p % w
			y := p / w
			if x < x1 {
				x1 = x
			}
			if x > x2 {
				x2 = x
			}
			if y < y1 {
				y1 = y
			}
			if y > y2 {
				y2 = y
			}
			hole_idx << p
		} else {
			k[p] = f32(1.0)
		}
	}
	if x2 < 0 {
		return rgba.clone()
	}
	synth_push_pull(mut v, k, w, h)

	// 24 iterations of Jacobi 4-neighbor Laplace smoothing strictly inside the hole.
	mut tmp := []f32{len: hole_idx.len * 4}
	for _ in 0 .. 24 {
		for j, p in hole_idx {
			x := p % w
			y := p / w
			l := if x > 0 { p - 1 } else { p }
			r := if x + 1 < w { p + 1 } else { p }
			u := if y > 0 { p - w } else { p }
			dn := if y + 1 < h { p + w } else { p }
			jo := j * 4
			for c := 0; c < 4; c++ {
				tmp[jo + c] = (v[l * 4 + c] + v[r * 4 + c] + v[u * 4 + c] + v[dn * 4 + c]) * f32(0.25)
			}
		}
		for j, p in hole_idx {
			po := p * 4
			jo := j * 4
			v[po] = tmp[jo]
			v[po + 1] = tmp[jo + 1]
			v[po + 2] = tmp[jo + 2]
			v[po + 3] = tmp[jo + 3]
		}
	}

	// Score 4 cardinal neighbor patches for maximum clean overlap and transfer high-freq detail.
	bw := x2 - x1 + 3
	bh := y2 - y1 + 3
	dirs := [[bw, 0], [-bw, 0], [0, bh], [0, -bh]]
	mut best_dx := 0
	mut best_dy := 0
	mut best_score := 0
	for d in dirs {
		mut sc := 0
		for p in hole_idx {
			nx := (p % w) + d[0]
			ny := (p / w) + d[1]
			if nx >= 0 && ny >= 0 && nx < w && ny < h && hole[ny * w + nx] == 0 {
				sc++
			}
		}
		if sc > best_score {
			best_score = sc
			best_dx = d[0]
			best_dy = d[1]
		}
	}
	blur := if best_score > 0 { synth_blur_rgba_f32(rgba, w, h, 2) } else { []f32{} }
	mut out := rgba.clone()
	for p in hole_idx {
		po := p * 4
		a := clamp_f32(v[po + 3], f32(0.0), f32(255.0))
		inv_a := if a > f32(1e-4) { f32(255.0) / a } else { f32(0.0) }
		nx := (p % w) + best_dx
		ny := (p / w) + best_dy
		has_tex := best_score > 0 && nx >= 0 && ny >= 0 && nx < w && ny < h
			&& hole[ny * w + nx] == 0
		q := if has_tex { (ny * w + nx) * 4 } else { 0 }
		for c := 0; c < 3; c++ {
			mut val := v[po + c] * inv_a
			if has_tex {
				val += (f32(rgba[q + c]) - blur[q + c]) * f32(0.8)
			}
			out[po + c] = mask_clamp_u8_f32(val)
		}
		out[po + 3] = mask_clamp_u8_f32(a)
	}
	return out
}

// 3. Frequency-separated healing (low-freq Gaussian + high-freq linear-light residual)

// frequency_separated_heal_rgba transfers high-frequency texture (src - blur(src)) from
// (src_x, src_y) onto the low-frequency tone blur(dst) at (dst_x, dst_y) inside a circular
// brush of radius px, blending in premultiplied space.
pub fn frequency_separated_heal_rgba(rgba []u8, w int, h int, src_x f64, src_y f64, dst_x f64, dst_y f64, radius f64, blur_radius int, opacity f64, mask []u8) ![]u8 {
	if w <= 0 || h <= 0 || rgba.len != w * h * 4 {
		return error('frequency_separated_heal_rgba: invalid dims or buffer length')
	}
	rad := math.max(1.0, radius)
	op := clamp_f64(opacity, 0.0, 1.0)
	br := if blur_radius > 0 { blur_radius } else { mask_clamp_int(int(math.round(rad * 0.35)), 1, 24) }
	low := synth_blur_rgba_f32(rgba, w, h, br)
	mut out := rgba.clone()
	has_mask := mask.len == w * h
	x0 := mask_clamp_int(int(math.floor(dst_x - rad)), 0, w - 1)
	y0 := mask_clamp_int(int(math.floor(dst_y - rad)), 0, h - 1)
	x1 := mask_clamp_int(int(math.ceil(dst_x + rad)), 0, w - 1)
	y1 := mask_clamp_int(int(math.ceil(dst_y + rad)), 0, h - 1)
	dx_off := src_x - dst_x
	dy_off := src_y - dst_y

	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			rx := f64(x) - dst_x
			ry := f64(y) - dst_y
			d := math.sqrt(rx * rx + ry * ry) / rad
			if d >= 1.0 {
				continue
			}
			sx := int(math.round(f64(x) + dx_off))
			sy := int(math.round(f64(y) + dy_off))
			if sx < 0 || sy < 0 || sx >= w || sy >= h {
				continue
			}
			// Smooth radial falloff.
			falloff := (1.0 - d * d) * (1.0 - d * d)
			mut t := falloff * op
			if has_mask {
				t *= f64(mask[y * w + x]) / 255.0
			}
			if t <= 1e-6 {
				continue
			}
			di := (y * w + x) * 4
			si := (sy * w + sx) * 4
			// Low-freq destination + high-freq source residual.
			hr := clamp_f64(f64(low[di]) + (f64(rgba[si]) - f64(low[si])), 0.0, 255.0)
			hg := clamp_f64(f64(low[di + 1]) + (f64(rgba[si + 1]) - f64(low[si + 1])), 0.0, 255.0)
			hb := clamp_f64(f64(low[di + 2]) + (f64(rgba[si + 2]) - f64(low[si + 2])), 0.0, 255.0)
			ha := f64(rgba[di + 3])
			// Premultiplied mix.
			da := f64(out[di + 3])
			na := da + (ha - da) * t
			if na <= 0.5 {
				out[di + 3] = 0
			} else {
				inv_na := 1.0 / na
				out[di] = clamp_u8_val((f64(out[di]) * da + (hr * ha - f64(out[di]) * da) * t) * inv_na)
				out[di + 1] = clamp_u8_val((f64(out[di + 1]) * da + (hg * ha - f64(out[di + 1]) * da) * t) * inv_na)
				out[di + 2] = clamp_u8_val((f64(out[di + 2]) * da + (hb * ha - f64(out[di + 2]) * da) * t) * inv_na)
				out[di + 3] = clamp_u8_val(na)
			}
		}
	}
	return out
}

// 4. Non-degrading backward-displacement liquify field + reconstruct

pub struct LiquifyField {
pub:
	w int
	h int
pub mut:
	dx []f32
	dy []f32
}

pub fn new_liquify_field(w int, h int) !LiquifyField {
	if w <= 0 || h <= 0 {
		return error('new_liquify_field: invalid dims ${w}x${h}')
	}
	return LiquifyField{
		w:  w
		h:  h
		dx: []f32{len: w * h}
		dy: []f32{len: w * h}
	}
}

fn sample_field_f32(a []f32, w int, h int, x_in f64, y_in f64) f64 {
	x := clamp_f64(x_in, 0.0, f64(w - 1))
	y := clamp_f64(y_in, 0.0, f64(h - 1))
	x0 := int(math.floor(x))
	y0 := int(math.floor(y))
	x1 := if x0 + 1 < w { x0 + 1 } else { w - 1 }
	y1 := if y0 + 1 < h { y0 + 1 } else { h - 1 }
	fx := x - f64(x0)
	fy := y - f64(y0)
	top := f64(a[y0 * w + x0]) * (1.0 - fx) + f64(a[y0 * w + x1]) * fx
	bot := f64(a[y1 * w + x0]) * (1.0 - fx) + f64(a[y1 * w + x1]) * fx
	return top * (1.0 - fy) + bot * fy
}

// apply_dab composes one brush dab into the backward-displacement field using a temporary
// bbox buffer so every lookup reads the pre-dab field. Supports warp/push, reconstruct,
// bloat, pucker/pinch, twirl_cw/swirl, and twirl_ccw. Returns touched dirty rect [x,y,w,h].
pub fn (mut f LiquifyField) apply_dab(kind string, cx f64, cy f64, radius f64, pressure f64, density f64, mx f64, my f64, rate f64) [4]int {
	rad := math.max(1.0, radius)
	x0 := mask_clamp_int(int(math.floor(cx - rad)), 0, f.w - 1)
	y0 := mask_clamp_int(int(math.floor(cy - rad)), 0, f.h - 1)
	x1 := mask_clamp_int(int(math.ceil(cx + rad)), 0, f.w - 1)
	y1 := mask_clamp_int(int(math.ceil(cy + rad)), 0, f.h - 1)
	if x1 < x0 || y1 < y0 {
		return [4]int{}
	}
	bw := x1 - x0 + 1
	bh := y1 - y0 + 1
	mut ndx := []f32{len: bw * bh}
	mut ndy := []f32{len: bw * bh}
	power := 1.0 + clamp_f64(density, 0.0, 1.0) * 3.0
	pres := clamp_f64(pressure, 0.0, 1.0)
	rt := clamp_f64(rate, 0.0, 1.0)
	k_norm := kind.trim_space().to_lower()

	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			rx := f64(x) - cx
			ry := f64(y) - cy
			d := math.sqrt(rx * rx + ry * ry) / rad
			i := y * f.w + x
			bi := (y - y0) * bw + (x - x0)
			if d >= 1.0 {
				ndx[bi] = f.dx[i]
				ndy[bi] = f.dy[i]
				continue
			}
			wgt := math.pow(1.0 - d * d, power) * pres
			if k_norm == 'reconstruct' {
				k_scale := f32(1.0 - wgt * rt)
				ndx[bi] = f.dx[i] * k_scale
				ndy[bi] = f.dy[i] * k_scale
				continue
			}
			mut qx := f64(x)
			mut qy := f64(y)
			match k_norm {
				'', 'warp', 'push' {
					qx = f64(x) - mx * wgt
					qy = f64(y) - my * wgt
				}
				'bloat' {
					s := wgt * rt * 0.15
					qx = f64(x) - rx * s
					qy = f64(y) - ry * s
				}
				'pucker', 'pinch' {
					s := -wgt * rt * 0.15
					qx = f64(x) - rx * s
					qy = f64(y) - ry * s
				}
				'twirl_cw', 'swirl', 'twirl' {
					a := -wgt * rt * (math.pi * 0.28)
					ca := math.cos(a)
					sa := math.sin(a)
					qx = cx + rx * ca - ry * sa
					qy = cy + rx * sa + ry * ca
				}
				'twirl_ccw' {
					a := wgt * rt * (math.pi * 0.28)
					ca := math.cos(a)
					sa := math.sin(a)
					qx = cx + rx * ca - ry * sa
					qy = cy + rx * sa + ry * ca
				}
				else {
					qx = f64(x) - mx * wgt
					qy = f64(y) - my * wgt
				}
			}
			ndx[bi] = f32(sample_field_f32(f.dx, f.w, f.h, qx, qy) + qx - f64(x))
			ndy[bi] = f32(sample_field_f32(f.dy, f.w, f.h, qx, qy) + qy - f64(y))
		}
	}
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			i := y * f.w + x
			bi := (y - y0) * bw + (x - x0)
			f.dx[i] = ndx[bi]
			f.dy[i] = ndy[bi]
		}
	}
	return [x0, y0, bw, bh]!
}

// render_rgba resamples untouched orig through the backward displacement field using
// premultiplied alpha-weighted bilinear sampling (zero iterative blur degradation).
pub fn (f &LiquifyField) render_rgba(orig []u8, w int, h int) ![]u8 {
	if w <= 0 || h <= 0 || orig.len != w * h * 4 {
		return error('LiquifyField.render_rgba: invalid dims or buffer length')
	}
	mut out := []u8{len: w * h * 4}
	sx := f64(f.w) / f64(w)
	sy := f64(f.h) / f64(h)
	same_res := f.w == w && f.h == h
	for y := 0; y < h; y++ {
		fy := (f64(y) + 0.5) * sy - 0.5
		for x := 0; x < w; x++ {
			mut px := f64(x)
			mut py := f64(y)
			if same_res {
				i := y * w + x
				px += f64(f.dx[i])
				py += f64(f.dy[i])
			} else {
				fx := (f64(x) + 0.5) * sx - 0.5
				px += sample_field_f32(f.dx, f.w, f.h, fx, fy) / sx
				py += sample_field_f32(f.dy, f.w, f.h, fx, fy) / sy
			}
			c := sample_rgba_premul_bilinear(orig, w, h, px, py)
			o := (y * w + x) * 4
			out[o] = c[0]
			out[o + 1] = c[1]
			out[o + 2] = c[2]
			out[o + 3] = c[3]
		}
	}
	return out
}

// 5. 4x4 Bicubic Bezier patch mesh warp with +0.6px centroid-grown anti-seam overlap

pub struct Vec2F {
pub:
	x f64
	y f64
}

fn bernstein3(t f64) [4]f64 {
	s := 1.0 - t
	return [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]!
}

fn bezier_patch_eval(grid []Vec2F, u f64, v f64) Vec2F {
	bu := bernstein3(u)
	bv := bernstein3(v)
	mut x := 0.0
	mut y := 0.0
	for j := 0; j < 4; j++ {
		for i := 0; i < 4; i++ {
			wgt := bv[j] * bu[i]
			p := grid[j * 4 + i]
			x += wgt * p.x
			y += wgt * p.y
		}
	}
	return Vec2F{
		x: x
		y: y
	}
}

pub fn bezier_identity_grid(w f64, h f64) []Vec2F {
	mut g := []Vec2F{cap: 16}
	for j := 0; j < 4; j++ {
		for i := 0; i < 4; i++ {
			g << Vec2F{
				x: (w * f64(i)) / 3.0
				y: (h * f64(j)) / 3.0
			}
		}
	}
	return g
}

pub fn bezier_preset_grid(preset string, w f64, h f64, bend_pct f64) ![]Vec2F {
	b := clamp_f64(bend_pct, -100.0, 100.0) / 100.0
	mut g := bezier_identity_grid(w, h)
	cx := w * 0.5
	cy := h * 0.5
	mode := preset.trim_space().to_lower()
	if mode == '' || mode == 'none' || mode == 'identity' {
		return g
	}
	for k := 0; k < 16; k++ {
		i := k % 4
		j := k / 4
		u := f64(i) / 3.0
		v := f64(j) / 3.0
		inner := i == 1 || i == 2
		edge_row := j == 0 || j == 3
		edge_col := i == 0 || i == 3
		mut px := g[k].x
		mut py := g[k].y
		match mode {
			'arc' {
				if inner {
					py -= b * h * 0.6
				}
				px += (u - 0.5) * w * b * 0.4 * (1.0 - 2.0 * v)
			}
			'bulge' {
				if inner {
					py -= b * h * 0.45 * (1.0 - 2.0 * v)
				}
			}
			'flag' {
				if i == 1 {
					py -= b * h * 0.5
				}
				if i == 2 {
					py += b * h * 0.5
				}
			}
			'wave' {
				if inner {
					sign := if i == 1 { -1.0 } else { 1.0 }
					py += sign * b * h * (0.5 - 0.75 * v)
				}
			}
			'fish' {
				if inner {
					py -= b * h * 0.4 * (1.0 - 2.0 * v)
				}
				if i == 3 {
					py += b * h * 0.3 * (1.0 - 2.0 * v)
				}
			}
			'rise' {
				if i >= 2 {
					py -= b * h * 0.5 * (if i == 2 { 0.5 } else { 1.0 })
				}
				if i == 1 {
					py += b * h * 0.1
				}
			}
			'inflate' {
				if edge_row && inner {
					py += (if j == 0 { -1.0 } else { 1.0 }) * b * h * 0.4
				}
				if edge_col && (j == 1 || j == 2) {
					px += (if i == 0 { -1.0 } else { 1.0 }) * b * w * 0.4
				}
			}
			'twist' {
				a := b * (math.pi * 0.25) * (2.0 * v - 1.0)
				dx := px - cx
				dy := py - cy
				px = cx + dx * math.cos(a) - dy * math.sin(a)
				py = cy + dx * math.sin(a) + dy * math.cos(a)
			}
			else {
				return error('unsupported mesh_warp preset: ${preset}')
			}
		}
		g[k] = Vec2F{
			x: px
			y: py
		}
	}
	return g
}

fn grow_tri_vertex(p Vec2F, mx f64, my f64, grow_px f64) Vec2F {
	dx := p.x - mx
	dy := p.y - my
	len := math.sqrt(dx * dx + dy * dy)
	if len <= 1e-9 {
		return p
	}
	return Vec2F{
		x: p.x + (dx / len) * grow_px
		y: p.y + (dy / len) * grow_px
	}
}

fn raster_mesh_tri(src []u8, mut dst []u8, w int, h int, s0 Vec2F, s1 Vec2F, s2 Vec2F, d0 Vec2F, d1 Vec2F, d2 Vec2F) {
	// Inverse affine mapping from destination triangle (d0,d1,d2) to source (s0,s1,s2).
	den := (d1.x - d0.x) * (d2.y - d0.y) - (d2.x - d0.x) * (d1.y - d0.y)
	if math.abs(den) < 1e-9 {
		return
	}
	inv_den := 1.0 / den
	// Grow clip triangle by +0.6px radially from centroid to eliminate subpixel hairline seams.
	mx := (d0.x + d1.x + d2.x) / 3.0
	my := (d0.y + d1.y + d2.y) / 3.0
	g0 := grow_tri_vertex(d0, mx, my, 0.6)
	g1 := grow_tri_vertex(d1, mx, my, 0.6)
	g2 := grow_tri_vertex(d2, mx, my, 0.6)

	min_x := mask_clamp_int(int(math.floor(math.min(g0.x, math.min(g1.x, g2.x)))), 0, w - 1)
	max_x := mask_clamp_int(int(math.ceil(math.max(g0.x, math.max(g1.x, g2.x)))), 0, w - 1)
	min_y := mask_clamp_int(int(math.floor(math.min(g0.y, math.min(g1.y, g2.y)))), 0, h - 1)
	max_y := mask_clamp_int(int(math.ceil(math.max(g0.y, math.max(g1.y, g2.y)))), 0, h - 1)
	g_den := (g1.x - g0.x) * (g2.y - g0.y) - (g2.x - g0.x) * (g1.y - g0.y)
	if math.abs(g_den) < 1e-9 {
		return
	}
	inv_gden := 1.0 / g_den

	for y := min_y; y <= max_y; y++ {
		py := f64(y) + 0.5
		for x := min_x; x <= max_x; x++ {
			px := f64(x) + 0.5
			// Point-in-grown-triangle test via barycentric coordinates.
			gw1 := ((g1.y - g2.y) * (px - g2.x) + (g2.x - g1.x) * (py - g2.y)) * inv_gden
			gw2 := ((g2.y - g0.y) * (px - g2.x) + (g0.x - g2.x) * (py - g2.y)) * inv_gden
			gw0 := 1.0 - gw1 - gw2
			// Barycentrics are already normalized by g_den, so [0, 1] holds for both orientations.
			inside := gw0 >= -1e-6 && gw1 >= -1e-6 && gw2 >= -1e-6
			if !inside {
				continue
			}
			// Exact un-grown barycentrics for distortion-free UV mapping.
			b1 := ((px - d0.x) * (d2.y - d0.y) - (d2.x - d0.x) * (py - d0.y)) * inv_den
			b2 := ((d1.x - d0.x) * (py - d0.y) - (px - d0.x) * (d1.y - d0.y)) * inv_den
			b0 := 1.0 - b1 - b2
			su := b0 * s0.x + b1 * s1.x + b2 * s2.x
			sv := b0 * s0.y + b1 * s1.y + b2 * s2.y
			c := sample_rgba_premul_bilinear(src, w, h, su - 0.5, sv - 0.5)
			o := (y * w + x) * 4
			dst[o] = c[0]
			dst[o + 1] = c[1]
			dst[o + 2] = c[2]
			dst[o + 3] = c[3]
		}
	}
}

// mesh_warp_bezier_rgba warps src through a 16-point (4x4 row-major) bicubic Bezier
// control grid subdivided into subdiv x subdiv quads (2 triangles each) with +0.6px
// anti-seam overlap and premultiplied alpha-weighted bilinear sampling.
pub fn mesh_warp_bezier_rgba(src []u8, w int, h int, grid []Vec2F, subdiv int) ![]u8 {
	if w <= 0 || h <= 0 || src.len != w * h * 4 {
		return error('mesh_warp_bezier_rgba: invalid dims or buffer length')
	}
	if grid.len != 16 {
		return error('mesh_warp_bezier_rgba: expected 16 control points, got ${grid.len}')
	}
	n := mask_clamp_int(subdiv, 2, 48)
	mut dst_pts := []Vec2F{cap: (n + 1) * (n + 1)}
	for j := 0; j <= n; j++ {
		v := f64(j) / f64(n)
		for i := 0; i <= n; i++ {
			u := f64(i) / f64(n)
			dst_pts << bezier_patch_eval(grid, u, v)
		}
	}
	mut out := []u8{len: w * h * 4}
	fw := f64(w)
	fh := f64(h)
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			k := j * (n + 1) + i
			p00 := dst_pts[k]
			p10 := dst_pts[k + 1]
			p01 := dst_pts[k + n + 1]
			p11 := dst_pts[k + n + 2]
			s00 := Vec2F{ x: (f64(i) / f64(n)) * fw, y: (f64(j) / f64(n)) * fh }
			s10 := Vec2F{ x: (f64(i + 1) / f64(n)) * fw, y: s00.y }
			s01 := Vec2F{ x: s00.x, y: (f64(j + 1) / f64(n)) * fh }
			s11 := Vec2F{ x: s10.x, y: s01.y }
			raster_mesh_tri(src, mut out, w, h, s00, s10, s11, p00, p10, p11)
			raster_mesh_tri(src, mut out, w, h, s00, s11, s01, p00, p11, p01)
		}
	}
	return out
}

fn sel_mask_to_opaque_rgba(sel []u8, w int, h int) []u8 {
	n := w * h
	mut out := []u8{len: n * 4}
	for i := 0; i < n; i++ {
		v := sel[i]
		o := i * 4
		out[o] = v
		out[o + 1] = v
		out[o + 2] = v
		out[o + 3] = 255
	}
	return out
}

fn opaque_rgba_to_sel_mask(rgba []u8, w int, h int) []u8 {
	n := w * h
	mut out := []u8{len: n}
	for i := 0; i < n; i++ {
		out[i] = rgba[i * 4]
	}
	return out
}

fn spot_heal_feather_mask_u8(mask []u8, w int, h int, radius int) []u8 {
	r := mask_clamp_int(radius, 1, 32)
	n := w * h
	mut a := []f32{len: n}
	mut b := []f32{len: n}
	for i := 0; i < n; i++ {
		a[i] = f32(mask[i])
	}
	norm := f32(1.0) / f32(2 * r + 1)
	for _ in 0 .. 2 {
		for y := 0; y < h; y++ {
			row := y * w
			mut s := f32(0.0)
			for k := -r; k <= r; k++ {
				s += a[row + mask_clamp_int(k, 0, w - 1)]
			}
			for x := 0; x < w; x++ {
				b[row + x] = s * norm
				s += a[row + mask_clamp_int(x + r + 1, 0, w - 1)] - a[row + mask_clamp_int(x - r, 0, w - 1)]
			}
		}
		for x := 0; x < w; x++ {
			mut s := f32(0.0)
			for k := -r; k <= r; k++ {
				s += b[mask_clamp_int(k, 0, h - 1) * w + x]
			}
			for y := 0; y < h; y++ {
				a[y * w + x] = s * norm
				s += b[mask_clamp_int(y + r + 1, 0, h - 1) * w + x] - b[mask_clamp_int(y - r, 0, h - 1) * w + x]
			}
		}
	}
	mut out := []u8{len: n}
	for i := 0; i < n; i++ {
		out[i] = mask_clamp_u8_f32(a[i])
	}
	return out
}

// Helper for image_ops_exec dispatch of clean.* and xform.mesh_warp / liquify field ops.
fn exec_clean_synth_op(op_name string, item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	match op_name {
		'clean.content_aware_fill' {
			if mask.len != w * h {
				return error('clean.content_aware_fill requires active selection mask')
			}
			ps := param_int(item.params, 'patch_size', param_int(item.params, 'patch', 7))
			color_adapt := param_f64(item.params, 'color_adapt', 1.0) != 0.0
			return content_aware_fill_rgba(rgba, mask, w, h, ps, color_adapt)
		}
		'clean.spot_heal' {
			if mask.len != w * h {
				return error('clean.spot_heal requires active selection mask')
			}
			expand_r := if 'radius' in item.params {
				mask_clamp_int(int(math.round(item.params['radius'])), 0, 64)
			} else {
				0
			}
			hardness := if 'hardness' in item.params {
				clamp_f64(item.params['hardness'], 0.0, 1.0)
			} else {
				1.0
			}
			eff_mask := if expand_r > 0 {
				morph_dilate_u8(mask, w, h, 1, expand_r)!
			} else {
				mask
			}
			healed := spot_heal_push_pull_rgba(rgba, eff_mask, w, h)!
			if hardness >= 0.999 {
				return healed
			}
			feather_r := mask_clamp_int(int(math.round((1.0 - hardness) * f64(if expand_r > 0 {
				expand_r
			} else {
				4
			}))), 1, 32)
			soft_mask := spot_heal_feather_mask_u8(eff_mask, w, h, feather_r)
			return blend_comp_with_mask(rgba, healed, soft_mask, w, h, 4)
		}
		'clean.freq_heal' {
			sx := param_f64(item.params, 'src_x', 0.25) * f64(w)
			sy := param_f64(item.params, 'src_y', 0.25) * f64(h)
			dx := param_f64(item.params, 'dst_x', 0.5) * f64(w)
			dy := param_f64(item.params, 'dst_y', 0.5) * f64(h)
			rad := param_f64(item.params, 'radius', 12.0)
			br := param_int(item.params, 'blur_radius', 0)
			op := param_f64(item.params, 'opacity', 1.0)
			return frequency_separated_heal_rgba(rgba, w, h, sx, sy, dx, dy, rad, br, op, mask)
		}
		else {
			return error('unknown clean op: ${item.op}')
		}
	}
}

fn exec_mesh_warp_op(item &ImageOpItem, rgba []u8, cur_sel []u8, w int, h int) !([]u8, []u8) {
	subdiv := param_int(item.params, 'subdiv', 16)
	mut grid := []Vec2F{}
	if item.points.len == 32 {
		mut is_norm := true
		for v in item.points {
			if math.abs(f64(v)) > 2.0 {
				is_norm = false
				break
			}
		}
		for i := 0; i < 16; i++ {
			px := f64(item.points[i * 2])
			py := f64(item.points[i * 2 + 1])
			grid << Vec2F{
				x: if is_norm { px * f64(w) } else { px }
				y: if is_norm { py * f64(h) } else { py }
			}
		}
	} else if item.mode.trim_space().len > 0 {
		bend := param_f64(item.params, 'bend', 35.0)
		grid = bezier_preset_grid(item.mode, f64(w), f64(h), bend)!
	} else {
		grid = bezier_identity_grid(f64(w), f64(h))
	}
	out_rgba := mesh_warp_bezier_rgba(rgba, w, h, grid, subdiv)!
	mut out_sel := cur_sel.clone()
	if cur_sel.len == w * h && has_nonzero_mask(cur_sel) {
		warped_sel := mesh_warp_bezier_rgba(sel_mask_to_opaque_rgba(cur_sel, w, h), w, h, grid, subdiv)!
		out_sel = opaque_rgba_to_sel_mask(warped_sel, w, h)
	}
	return out_rgba, out_sel
}

fn exec_liquify_field_op(item &ImageOpItem, rgba []u8, cur_sel []u8, w int, h int) !([]u8, []u8) {
	mut field := new_liquify_field(w, h)!
	if item.strokes.len >= 7 && item.strokes.len % 7 == 0 {
		n_s := item.strokes.len / 7
		for i := 0; i < n_s; i++ {
			base := i * 7
			k_id := int(math.round(f64(item.strokes[base])))
			kind := match k_id {
				0 { 'warp' }
				1 { 'bloat' }
				2 { 'pucker' }
				3 { 'twirl_cw' }
				4 { 'reconstruct' }
				5 { 'twirl_ccw' }
				else { 'warp' }
			}
			field.apply_dab(kind, f64(item.strokes[base + 1]), f64(item.strokes[base + 2]),
				f64(item.strokes[base + 5]), 1.0, 0.5, f64(item.strokes[base + 3]),
				f64(item.strokes[base + 4]), math.abs(f64(item.strokes[base + 6])))
		}
	} else {
		min_dim := if w < h { w } else { h }
		mut r_px := param_f64(item.params, 'radius', 0.15)
		if r_px <= 1.0 {
			r_px *= f64(min_dim)
		}
		field.apply_dab(item.mode, param_f64(item.params, 'cx', 0.5) * f64(w),
			param_f64(item.params, 'cy', 0.5) * f64(h), r_px,
			param_f64(item.params, 'pressure', 1.0), param_f64(item.params, 'density', 0.5),
			param_f64(item.params, 'dx', 0.05) * f64(w),
			param_f64(item.params, 'dy', 0.0) * f64(h),
			param_f64(item.params, 'strength', 0.5))
	}
	out_rgba := field.render_rgba(rgba, w, h)!
	mut out_sel := cur_sel.clone()
	if cur_sel.len == w * h && has_nonzero_mask(cur_sel) {
		warped_sel := field.render_rgba(sel_mask_to_opaque_rgba(cur_sel, w, h), w, h)!
		out_sel = opaque_rgba_to_sel_mask(warped_sel, w, h)
	}
	return out_rgba, out_sel
}
