module imaging

import math
import diffusion.core

const comp_alpha_eps = f32(1e-6)
const comp_bg_floor = f64(1e-4)
const comp_airlight_floor = f32(1e-4)

fn validate_mask_img(img &core.DecodedPixels, label string) ! {
	if img.width <= 0 || img.height <= 0 || img.width > max_postproc_dim
		|| img.height > max_postproc_dim {
		return error('${label}: invalid mask dims ${img.width}x${img.height} (expected [1, ${max_postproc_dim}])')
	}
	if i64(img.width) * i64(img.height) > max_postproc_pixels {
		return error('${label}: mask pixel count exceeds ${max_postproc_pixels}')
	}
	if img.channels != 1 && img.channels != 3 && img.channels != 4 {
		return error('${label}: unsupported mask channels=${img.channels} (expected 1, 3, or 4)')
	}
	expected := i64(img.width) * i64(img.height) * i64(img.channels)
	if i64(img.pixels.len) != expected {
		return error('${label}: mask pixel length mismatch (${img.pixels.len} vs ${expected})')
	}
}

fn require_same_dims(a &core.DecodedPixels, b &core.DecodedPixels, label string) ! {
	if a.width != b.width || a.height != b.height {
		return error('${label}: dimension mismatch (${a.width}x${a.height} vs ${b.width}x${b.height})')
	}
}

@[inline]
fn clamp_f32_01(v f32) f32 {
	if math.is_nan(f64(v)) || v <= 0.0 {
		return 0.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

@[inline]
fn clamp_f64_01(v f64) f64 {
	if math.is_nan(v) || v <= 0.0 {
		return 0.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

@[inline]
fn mirror_coord(idx int, limit int) int {
	if limit <= 1 {
		return 0
	}
	mut i := idx
	for i < 0 || i >= limit {
		if i < 0 {
			i = -i - 1
		}
		if i >= limit {
			i = 2 * limit - 1 - i
		}
	}
	return i
}

@[inline]
fn clamp_coord(idx int, limit int) int {
	if idx < 0 {
		return 0
	}
	if idx >= limit {
		return limit - 1
	}
	return idx
}

@[inline]
fn srgb_u8_to_linear_lut() []f32 {
	mut lut := []f32{len: 256}
	for i := 0; i < 256; i++ {
		lut[i] = srgb_to_linear_f32(f32(i) / 255.0)
	}
	return lut
}

@[inline]
fn linear_to_srgb_u8(l f32) u8 {
	s := linear_to_srgb_f32(l)
	return core.clamp_u8_f64(f64(s) * 255.0)
}

@[inline]
fn f32_01_to_u8(v f32) u8 {
	return core.clamp_u8_f64(f64(clamp_f32_01(v)) * 255.0)
}

@[inline]
fn read_mask_f32(mask_img &core.DecodedPixels, idx int) f32 {
	off := idx * mask_img.channels
	if mask_img.channels == 1 {
		return f32(mask_img.pixels[off]) / 255.0
	}
	r := f32(mask_img.pixels[off]) / 255.0
	g := f32(mask_img.pixels[off + 1]) / 255.0
	b := f32(mask_img.pixels[off + 2]) / 255.0
	return clamp_f32_01(0.2126 * r + 0.7152 * g + 0.0722 * b)
}

@[inline]
fn luma_f64_rgb(r f64, g f64, b f64) f64 {
	return clamp_f64_01(0.2126 * r + 0.7152 * g + 0.0722 * b)
}

// srgb_to_linear_f32 converts an IEC 61966-2-1 sRGB sample in [0, 1] to linear light.
fn srgb_to_linear_f32(c f32) f32 {
	x := clamp_f32_01(c)
	if x <= 0.04045 {
		return x / 12.92
	}
	return clamp_f32_01(f32(math.pow((f64(x) + 0.055) / 1.055, 2.4)))
}

// linear_to_srgb_f32 converts a linear light sample in [0, 1] to IEC 61966-2-1 sRGB.
fn linear_to_srgb_f32(l f32) f32 {
	x := clamp_f32_01(l)
	if x <= 0.0031308 {
		return x * 12.92
	}
	return clamp_f32_01(f32(1.055 * math.pow(f64(x), 1.0 / 2.4) - 0.055))
}

// composite_over_premul_linear composites fg over bg using premultiplied alpha in linear light.
pub fn composite_over_premul_linear(fg &core.DecodedPixels, bg &core.DecodedPixels) !core.DecodedPixels {
	validate_postproc_img(fg, 'composite_fg')!
	validate_postproc_img(bg, 'composite_bg')!
	require_same_dims(fg, bg, 'composite_over_premul_linear')!
	lut := srgb_u8_to_linear_lut()
	n := fg.width * fg.height
	mut out := []u8{len: n * 4}
	for i := 0; i < n; i++ {
		fi := i * fg.channels
		bi := i * bg.channels
		oi := i * 4
		fa := if fg.channels == 4 { f32(fg.pixels[fi + 3]) / 255.0 } else { f32(1.0) }
		ba := if bg.channels == 4 { f32(bg.pixels[bi + 3]) / 255.0 } else { f32(1.0) }
		inv_fa := f32(1.0) - fa
		out_a := clamp_f32_01(fa + ba * inv_fa)
		if out_a <= comp_alpha_eps {
			out[oi] = 0
			out[oi + 1] = 0
			out[oi + 2] = 0
			out[oi + 3] = 0
			continue
		}
		for c := 0; c < 3; c++ {
			fc := lut[fg.pixels[fi + c]]
			bc := lut[bg.pixels[bi + c]]
			cp := fc * fa + bc * ba * inv_fa
			out[oi + c] = linear_to_srgb_u8(cp / out_a)
		}
		out[oi + 3] = f32_01_to_u8(out_a)
	}
	return core.DecodedPixels{
		pixels:   out
		width:    fg.width
		height:   fg.height
		channels: 4
		mime:     'image/png'
	}
}

// atrous_lowpass_plane applies multi-scale separable 3-tap [1,2,1]/4 smoothing at stride 2^i,
// algebraically equivalent to the 2D 3x3 binomial kernel [1,2,1;2,4,2;1,2,1]/16.
fn atrous_lowpass_plane(src []f32, w int, h int, levels int) []f32 {
	n := w * h
	mut cur := src.clone()
	mut tmp := []f32{len: n}
	mut next := []f32{len: n}
	for lv := 0; lv < levels; lv++ {
		stride := 1 << lv
		for y := 0; y < h; y++ {
			row := y * w
			for x := 0; x < w; x++ {
				xl := mirror_coord(x - stride, w)
				xr := mirror_coord(x + stride, w)
				tmp[row + x] = 0.25 * cur[row + xl] + 0.5 * cur[row + x] + 0.25 * cur[row + xr]
			}
		}
		for y := 0; y < h; y++ {
			yu := mirror_coord(y - stride, h) * w
			yc := y * w
			yd := mirror_coord(y + stride, h) * w
			for x := 0; x < w; x++ {
				next[yc + x] = 0.25 * tmp[yu + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yd + x]
			}
		}
		for i := 0; i < n; i++ {
			cur[i] = next[i]
		}
	}
	return cur
}

// apply_frequency_color_lock transfers low-frequency color from color_ref while keeping detail_img high frequencies.
pub fn apply_frequency_color_lock(detail_img &core.DecodedPixels, color_ref &core.DecodedPixels, levels int, strength f32) !core.DecodedPixels {
	validate_postproc_img(detail_img, 'freq_lock_detail')!
	validate_postproc_img(color_ref, 'freq_lock_ref')!
	require_same_dims(detail_img, color_ref, 'apply_frequency_color_lock')!
	lv := if levels <= 0 {
		5
	} else if levels > 10 {
		10
	} else {
		levels
	}
	st := clamp_f32_01(strength)
	w := detail_img.width
	h := detail_img.height
	n := w * h
	lut := srgb_u8_to_linear_lut()
	mut det_ch := []f32{len: n}
	mut ref_ch := []f32{len: n}
	mut out := []u8{len: n * detail_img.channels}
	for c := 0; c < 3; c++ {
		for i := 0; i < n; i++ {
			det_ch[i] = lut[detail_img.pixels[i * detail_img.channels + c]]
			ref_ch[i] = lut[color_ref.pixels[i * color_ref.channels + c]]
		}
		det_low := atrous_lowpass_plane(det_ch, w, h, lv)
		ref_low := atrous_lowpass_plane(ref_ch, w, h, lv)
		for i := 0; i < n; i++ {
			high := det_ch[i] - det_low[i]
			locked := clamp_f32_01(high + ref_low[i])
			blended := clamp_f32_01(det_ch[i] + st * (locked - det_ch[i]))
			out[i * detail_img.channels + c] = linear_to_srgb_u8(blended)
		}
	}
	if detail_img.channels == 4 {
		for i := 0; i < n; i++ {
			out[i * 4 + 3] = detail_img.pixels[i * 4 + 3]
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: detail_img.channels
		mime:     detail_img.mime
	}
}

// box_mean_f64 computes an O(N) sliding-window box mean with exact border count normalization.
fn box_mean_f64(src []f64, w int, h int, radius int) []f64 {
	n := w * h
	if radius <= 0 {
		return src.clone()
	}
	mut horiz := []f64{len: n}
	for y := 0; y < h; y++ {
		row := y * w
		mut sum := 0.0
		mut x_hi := if radius < w { radius } else { w - 1 }
		for x := 0; x <= x_hi; x++ {
			sum += src[row + x]
		}
		for x := 0; x < w; x++ {
			x0 := if x - radius > 0 { x - radius } else { 0 }
			x1 := if x + radius < w { x + radius } else { w - 1 }
			if x > 0 {
				if x + radius < w {
					sum += src[row + x + radius]
				}
				if x - radius - 1 >= 0 {
					sum -= src[row + x - radius - 1]
				}
			}
			horiz[row + x] = sum / f64(x1 - x0 + 1)
		}
	}
	mut out := []f64{len: n}
	for x := 0; x < w; x++ {
		mut sum := 0.0
		mut y_hi := if radius < h { radius } else { h - 1 }
		for y := 0; y <= y_hi; y++ {
			sum += horiz[y * w + x]
		}
		for y := 0; y < h; y++ {
			y0 := if y - radius > 0 { y - radius } else { 0 }
			y1 := if y + radius < h { y + radius } else { h - 1 }
			if y > 0 {
				if y + radius < h {
					sum += horiz[(y + radius) * w + x]
				}
				if y - radius - 1 >= 0 {
					sum -= horiz[(y - radius - 1) * w + x]
				}
			}
			out[y * w + x] = sum / f64(y1 - y0 + 1)
		}
	}
	return out
}

fn downsample_plane_f64(src []f64, sw int, sh int, dw int, dh int) []f64 {
	mut dst := []f64{len: dw * dh}
	for dy := 0; dy < dh; dy++ {
		y0 := (dy * sh) / dh
		mut y1 := ((dy + 1) * sh) / dh
		if y1 <= y0 {
			y1 = y0 + 1
		}
		if y1 > sh {
			y1 = sh
		}
		for dx := 0; dx < dw; dx++ {
			x0 := (dx * sw) / dw
			mut x1 := ((dx + 1) * sw) / dw
			if x1 <= x0 {
				x1 = x0 + 1
			}
			if x1 > sw {
				x1 = sw
			}
			mut sum := 0.0
			mut cnt := 0
			for sy := y0; sy < y1; sy++ {
				row := sy * sw
				for sx := x0; sx < x1; sx++ {
					sum += src[row + sx]
					cnt++
				}
			}
			dst[dy * dw + dx] = if cnt > 0 { sum / f64(cnt) } else { 0.0 }
		}
	}
	return dst
}

fn bilinear_sample_f64(src []f64, sw int, sh int, u f64, v f64) f64 {
	x := if u < 0.0 {
		0.0
	} else if u > f64(sw - 1) {
		f64(sw - 1)
	} else {
		u
	}
	y := if v < 0.0 {
		0.0
	} else if v > f64(sh - 1) {
		f64(sh - 1)
	} else {
		v
	}
	x0 := int(x)
	y0 := int(y)
	x1 := if x0 + 1 < sw { x0 + 1 } else { x0 }
	y1 := if y0 + 1 < sh { y0 + 1 } else { y0 }
	fx := x - f64(x0)
	fy := y - f64(y0)
	v00 := src[y0 * sw + x0]
	v10 := src[y0 * sw + x1]
	v01 := src[y1 * sw + x0]
	v11 := src[y1 * sw + x1]
	top := v00 + (v10 - v00) * fx
	bot := v01 + (v11 - v01) * fx
	return top + (bot - top) * fy
}

// refine_mask_edge_aware refines coarse_mask against guide edges using a subsampled O(N) linear filter.
pub fn refine_mask_edge_aware(guide &core.DecodedPixels, coarse_mask &core.DecodedPixels, radius int, eps f32, subsample int) !core.DecodedPixels {
	validate_postproc_img(guide, 'edge_aware_guide')!
	validate_mask_img(coarse_mask, 'edge_aware_mask')!
	require_same_dims(guide, coarse_mask, 'refine_mask_edge_aware')!
	w := guide.width
	h := guide.height
	n := w * h
	r := if radius <= 0 {
		16
	} else if radius > 128 {
		128
	} else {
		radius
	}
	if math.is_nan(f64(eps)) || math.is_inf(f64(eps), 0) {
		return error('refine_mask_edge_aware: eps=${eps} must be finite')
	}
	e := if eps <= 0.0 { f64(1e-3) } else { f64(eps) }
	sub := if subsample <= 0 {
		1
	} else if subsample > 8 {
		8
	} else {
		subsample
	}
	mut guide_luma := []f64{len: n}
	mut mask_vals := []f64{len: n}
	for i := 0; i < n; i++ {
		gi := i * guide.channels
		gr := f64(guide.pixels[gi]) / 255.0
		gg := f64(guide.pixels[gi + 1]) / 255.0
		gb := f64(guide.pixels[gi + 2]) / 255.0
		guide_luma[i] = luma_f64_rgb(gr, gg, gb)
		mask_vals[i] = f64(read_mask_f32(coarse_mask, i))
	}
	sw := if sub > 1 && w > sub { (w + sub - 1) / sub } else { w }
	sh := if sub > 1 && h > sub { (h + sub - 1) / sub } else { h }
	sr := if sub > 1 {
		rad_s := r / sub
		if rad_s < 1 { 1 } else { rad_s }
	} else {
		r
	}
	i_s := if sw == w && sh == h { guide_luma } else { downsample_plane_f64(guide_luma, w, h, sw, sh) }
	p_s := if sw == w && sh == h { mask_vals } else { downsample_plane_f64(mask_vals, w, h, sw, sh) }
	sn := sw * sh
	mut ip_s := []f64{len: sn}
	mut ii_s := []f64{len: sn}
	for i := 0; i < sn; i++ {
		ip_s[i] = i_s[i] * p_s[i]
		ii_s[i] = i_s[i] * i_s[i]
	}
	mean_i := box_mean_f64(i_s, sw, sh, sr)
	mean_p := box_mean_f64(p_s, sw, sh, sr)
	mean_ip := box_mean_f64(ip_s, sw, sh, sr)
	mean_ii := box_mean_f64(ii_s, sw, sh, sr)
	mut a_s := []f64{len: sn}
	mut b_s := []f64{len: sn}
	for i := 0; i < sn; i++ {
		cov := mean_ip[i] - mean_i[i] * mean_p[i]
		mut var_i := mean_ii[i] - mean_i[i] * mean_i[i]
		if var_i < 0.0 || math.is_nan(var_i) {
			var_i = 0.0
		}
		a_i := cov / (var_i + e)
		a_s[i] = if math.is_nan(a_i) { 0.0 } else { a_i }
		b_s[i] = mean_p[i] - a_s[i] * mean_i[i]
	}
	mean_a := box_mean_f64(a_s, sw, sh, sr)
	mean_b := box_mean_f64(b_s, sw, sh, sr)
	out_ch := coarse_mask.channels
	mut out := []u8{len: n * out_ch}
	for y := 0; y < h; y++ {
		v := if sh == h { f64(y) } else { (f64(y) + 0.5) * f64(sh) / f64(h) - 0.5 }
		for x := 0; x < w; x++ {
			idx := y * w + x
			a_val, b_val := if sw == w && sh == h {
				mean_a[idx], mean_b[idx]
			} else {
				u := (f64(x) + 0.5) * f64(sw) / f64(w) - 0.5
				bilinear_sample_f64(mean_a, sw, sh, u, v), bilinear_sample_f64(mean_b, sw, sh, u, v)
			}
			q := clamp_f64_01(a_val * guide_luma[idx] + b_val)
			qb := core.clamp_u8_f64(q * 255.0)
			off := idx * out_ch
			if out_ch == 1 {
				out[off] = qb
			} else {
				out[off] = qb
				out[off + 1] = qb
				out[off + 2] = qb
				if out_ch == 4 {
					out[off + 3] = 255
				}
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: out_ch
		mime:     coarse_mask.mime
	}
}

struct PyrLevel {
	data []f32
	w    int
	h    int
}

const pyr_kernel = [f32(1.0), 4.0, 6.0, 4.0, 1.0]!

fn pyr_downsample(src []f32, sw int, sh int) PyrLevel {
	dw := (sw + 1) / 2
	dh := (sh + 1) / 2
	mut tmp := []f32{len: dw * sh}
	for y := 0; y < sh; y++ {
		row := y * sw
		trow := y * dw
		for dx := 0; dx < dw; dx++ {
			cx := dx * 2
			mut sum := f32(0.0)
			for k := -2; k <= 2; k++ {
				sx := mirror_coord(cx + k, sw)
				sum += pyr_kernel[k + 2] * src[row + sx]
			}
			tmp[trow + dx] = sum / 16.0
		}
	}
	mut dst := []f32{len: dw * dh}
	for dy := 0; dy < dh; dy++ {
		cy := dy * 2
		drow := dy * dw
		for dx := 0; dx < dw; dx++ {
			mut sum := f32(0.0)
			for k := -2; k <= 2; k++ {
				sy := mirror_coord(cy + k, sh)
				sum += pyr_kernel[k + 2] * tmp[sy * dw + dx]
			}
			dst[drow + dx] = sum / 16.0
		}
	}
	return PyrLevel{
		data: dst
		w:    dw
		h:    dh
	}
}

// pyr_upsample uses weight-normalized zero-insertion filtering so constant fields stay exact on odd dims.
fn pyr_upsample(src []f32, sw int, sh int, dw int, dh int) []f32 {
	mut tmp := []f32{len: dw * sh}
	for y := 0; y < sh; y++ {
		row := y * sw
		trow := y * dw
		for dx := 0; dx < dw; dx++ {
			mut sum := f32(0.0)
			mut wsum := f32(0.0)
			for k := -2; k <= 2; k++ {
				pos := dx + k
				if pos >= 0 && pos < dw && (pos & 1) == 0 {
					sx := pos / 2
					if sx < sw {
						wt := pyr_kernel[k + 2]
						sum += wt * src[row + sx]
						wsum += wt
					}
				}
			}
			tmp[trow + dx] = if wsum > 0.0 { sum / wsum } else { 0.0 }
		}
	}
	mut dst := []f32{len: dw * dh}
	for dy := 0; dy < dh; dy++ {
		drow := dy * dw
		for dx := 0; dx < dw; dx++ {
			mut sum := f32(0.0)
			mut wsum := f32(0.0)
			for k := -2; k <= 2; k++ {
				pos := dy + k
				if pos >= 0 && pos < dh && (pos & 1) == 0 {
					sy := pos / 2
					if sy < sh {
						wt := pyr_kernel[k + 2]
						sum += wt * tmp[sy * dw + dx]
						wsum += wt
					}
				}
			}
			dst[drow + dx] = if wsum > 0.0 { sum / wsum } else { 0.0 }
		}
	}
	return dst
}

fn build_smooth_pyramid(base []f32, w int, h int, levels int) []PyrLevel {
	mut pyr := []PyrLevel{cap: levels + 1}
	pyr << PyrLevel{
		data: base.clone()
		w:    w
		h:    h
	}
	for i := 0; i < levels; i++ {
		prev := pyr[i]
		if prev.w < 2 || prev.h < 2 {
			break
		}
		pyr << pyr_downsample(prev.data, prev.w, prev.h)
	}
	return pyr
}

fn pyramid_blend_plane(a []f32, b []f32, mask_pyr []PyrLevel, w int, h int, levels int) []f32 {
	ga := build_smooth_pyramid(a, w, h, levels)
	gb := build_smooth_pyramid(b, w, h, levels)
	top := ga.len - 1
	mut acc := []f32{len: ga[top].w * ga[top].h}
	for i := 0; i < acc.len; i++ {
		m := clamp_f32_01(mask_pyr[top].data[i])
		acc[i] = m * ga[top].data[i] + (1.0 - m) * gb[top].data[i]
	}
	for lv := top - 1; lv >= 0; lv-- {
		lw := ga[lv].w
		lh := ga[lv].h
		up_a := pyr_upsample(ga[lv + 1].data, ga[lv + 1].w, ga[lv + 1].h, lw, lh)
		up_b := pyr_upsample(gb[lv + 1].data, gb[lv + 1].w, gb[lv + 1].h, lw, lh)
		acc = pyr_upsample(acc, ga[lv + 1].w, ga[lv + 1].h, lw, lh)
		for i := 0; i < acc.len; i++ {
			la := ga[lv].data[i] - up_a[i]
			lb := gb[lv].data[i] - up_b[i]
			m := clamp_f32_01(mask_pyr[lv].data[i])
			acc[i] = acc[i] + m * la + (1.0 - m) * lb
		}
	}
	return acc
}

// pyramid_blend_rgba blends src_a and src_b across a multi-scale separable 5-tap pyramid in linear RGB.
pub fn pyramid_blend_rgba(src_a &core.DecodedPixels, src_b &core.DecodedPixels, mask_img &core.DecodedPixels, levels int) !core.DecodedPixels {
	validate_postproc_img(src_a, 'pyr_blend_a')!
	validate_postproc_img(src_b, 'pyr_blend_b')!
	validate_mask_img(mask_img, 'pyr_blend_mask')!
	require_same_dims(src_a, src_b, 'pyramid_blend_rgba')!
	require_same_dims(src_a, mask_img, 'pyramid_blend_rgba_mask')!
	w := src_a.width
	h := src_a.height
	n := w * h
	lut := srgb_u8_to_linear_lut()
	mut mask_base := []f32{len: n}
	for i := 0; i < n; i++ {
		mask_base[i] = read_mask_f32(mask_img, i)
	}
	mut out := []u8{len: n * 4}
	if w < 8 || h < 8 {
		for i := 0; i < n; i++ {
			m := mask_base[i]
			inv_m := f32(1.0) - m
			ai := i * src_a.channels
			bi := i * src_b.channels
			oi := i * 4
			aa := if src_a.channels == 4 { f32(src_a.pixels[ai + 3]) / 255.0 } else { f32(1.0) }
			ba := if src_b.channels == 4 { f32(src_b.pixels[bi + 3]) / 255.0 } else { f32(1.0) }
			out_a := clamp_f32_01(m * aa + inv_m * ba)
			out_a_u8 := f32_01_to_u8(out_a)
			if out_a_u8 == 0 {
				continue
			}
			for c := 0; c < 3; c++ {
				val := m * lut[src_a.pixels[ai + c]] * aa + inv_m * lut[src_b.pixels[bi + c]] * ba
				out[oi + c] = linear_to_srgb_u8(val / out_a)
			}
			out[oi + 3] = out_a_u8
		}
		return core.DecodedPixels{
			pixels:   out
			width:    w
			height:   h
			channels: 4
			mime:     'image/png'
		}
	}
	mut lv := if levels <= 0 {
		5
	} else if levels > 10 {
		10
	} else {
		levels
	}
	mut cw := w
	mut ch := h
	mut max_lv := 0
	for max_lv < lv && cw >= 4 && ch >= 4 {
		cw = (cw + 1) / 2
		ch = (ch + 1) / 2
		max_lv++
	}
	mask_pyr := build_smooth_pyramid(mask_base, w, h, max_lv)
	mut alpha_a := []f32{len: n}
	mut alpha_b := []f32{len: n}
	for i := 0; i < n; i++ {
		alpha_a[i] = if src_a.channels == 4 {
			f32(src_a.pixels[i * 4 + 3]) / 255.0
		} else {
			f32(1.0)
		}
		alpha_b[i] = if src_b.channels == 4 {
			f32(src_b.pixels[i * 4 + 3]) / 255.0
		} else {
			f32(1.0)
		}
	}
	blended_a := pyramid_blend_plane(alpha_a, alpha_b, mask_pyr, w, h, max_lv)
	mut pa := []f32{len: n}
	mut pb := []f32{len: n}
	for c := 0; c < 3; c++ {
		for i := 0; i < n; i++ {
			pa[i] = lut[src_a.pixels[i * src_a.channels + c]] * alpha_a[i]
			pb[i] = lut[src_b.pixels[i * src_b.channels + c]] * alpha_b[i]
		}
		blended := pyramid_blend_plane(pa, pb, mask_pyr, w, h, max_lv)
		for i := 0; i < n; i++ {
			oa := clamp_f32_01(blended_a[i])
			if f32_01_to_u8(oa) > 0 {
				out[i * 4 + c] = linear_to_srgb_u8(blended[i] / oa)
			}
		}
	}
	for i := 0; i < n; i++ {
		out[i * 4 + 3] = f32_01_to_u8(blended_a[i])
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
}

fn rb_gauss_seidel(mut u []f32, div []f32, interior []bool, rw int, rh int, iters int) {
	if rw < 3 || rh < 3 || iters <= 0 {
		return
	}
	for _ in 0 .. iters {
		for parity := 0; parity < 2; parity++ {
			for y := 1; y < rh - 1; y++ {
				row := y * rw
				mut x := 1 + ((y + 1 + parity) & 1)
				for x < rw - 1 {
					idx := row + x
					if interior[idx] {
						u[idx] = 0.25 * (u[idx - 1] + u[idx + 1] + u[idx - rw] + u[idx + rw] + div[idx])
					}
					x += 2
				}
			}
		}
	}
}

// gradient_domain_clone solves the 4-neighbor Dirichlet boundary problem inside the masked ROI.
pub fn gradient_domain_clone(src &core.DecodedPixels, dst &core.DecodedPixels, mask_img &core.DecodedPixels, mixed_gradient bool, coarse_iters int, fine_iters int) !core.DecodedPixels {
	validate_postproc_img(src, 'grad_clone_src')!
	validate_postproc_img(dst, 'grad_clone_dst')!
	validate_mask_img(mask_img, 'grad_clone_mask')!
	require_same_dims(src, dst, 'gradient_domain_clone')!
	require_same_dims(src, mask_img, 'gradient_domain_clone_mask')!
	w := src.width
	h := src.height
	mut min_x := w
	mut min_y := h
	mut max_x := -1
	mut max_y := -1
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if read_mask_f32(mask_img, y * w + x) > 0.5 {
				if x < min_x {
					min_x = x
				}
				if x > max_x {
					max_x = x
				}
				if y < min_y {
					min_y = y
				}
				if y > max_y {
					max_y = y
				}
			}
		}
	}
	mut out := dst.pixels.clone()
	if max_x < min_x || max_y < min_y {
		return core.DecodedPixels{
			pixels:   out
			width:    w
			height:   h
			channels: dst.channels
			mime:     dst.mime
		}
	}
	x0 := clamp_coord(min_x - 2, w)
	y0 := clamp_coord(min_y - 2, h)
	x1 := clamp_coord(max_x + 2, w)
	y1 := clamp_coord(max_y + 2, h)
	rw := x1 - x0 + 1
	rh := y1 - y0 + 1
	rn := rw * rh
	mut interior := []bool{len: rn}
	for ry := 0; ry < rh; ry++ {
		gy := y0 + ry
		for rx := 0; rx < rw; rx++ {
			gx := x0 + rx
			is_inner_roi := rx > 0 && rx < rw - 1 && ry > 0 && ry < rh - 1
			is_inner_img := gx > 0 && gx < w - 1 && gy > 0 && gy < h - 1
			if is_inner_roi && is_inner_img && read_mask_f32(mask_img, gy * w + gx) > 0.5 {
				interior[ry * rw + rx] = true
			}
		}
	}
	c_iters := if coarse_iters <= 0 {
		200
	} else if coarse_iters > 5000 {
		5000
	} else {
		coarse_iters
	}
	f_iters := if fine_iters <= 0 {
		400
	} else if fine_iters > 10000 {
		10000
	} else {
		fine_iters
	}
	lut := srgb_u8_to_linear_lut()
	mut u := []f32{len: rn}
	mut s_plane := []f32{len: rn}
	mut d_plane := []f32{len: rn}
	mut div := []f32{len: rn}
	use_coarse := rw >= 16 && rh >= 16
	cw := (rw + 1) / 2
	ch := (rh + 1) / 2
	mut c_interior := []bool{}
	if use_coarse {
		c_interior = []bool{len: cw * ch}
		for cy := 1; cy < ch - 1; cy++ {
			for cx := 1; cx < cw - 1; cx++ {
				ry := cy * 2
				rx := cx * 2
				if ry < rh && rx < rw && interior[ry * rw + rx] {
					c_interior[cy * cw + cx] = true
				}
			}
		}
	}
	mut cu := if use_coarse { []f32{len: cw * ch} } else { []f32{} }
	mut cdiv := if use_coarse { []f32{len: cw * ch} } else { []f32{} }
	for c := 0; c < 3; c++ {
		for ry := 0; ry < rh; ry++ {
			gy := y0 + ry
			for rx := 0; rx < rw; rx++ {
				gx := x0 + rx
				ridx := ry * rw + rx
				s_plane[ridx] = lut[src.pixels[(gy * w + gx) * src.channels + c]]
				d_plane[ridx] = lut[dst.pixels[(gy * w + gx) * dst.channels + c]]
				u[ridx] = d_plane[ridx]
				div[ridx] = 0.0
			}
		}
		for ry := 1; ry < rh - 1; ry++ {
			row := ry * rw
			for rx := 1; rx < rw - 1; rx++ {
				idx := row + rx
				if !interior[idx] {
					continue
				}
				sc := s_plane[idx]
				dc := d_plane[idx]
				mut dsum := f32(0.0)
				offsets := [idx - 1, idx + 1, idx - rw, idx + rw]!
				for ni in offsets {
					gs := sc - s_plane[ni]
					if mixed_gradient {
						gd := dc - d_plane[ni]
						dsum += if math.abs(f64(gs)) >= math.abs(f64(gd)) { gs } else { gd }
					} else {
						dsum += gs
					}
				}
				div[idx] = dsum
			}
		}
		if use_coarse {
			for cy := 0; cy < ch; cy++ {
				ry := if cy * 2 < rh { cy * 2 } else { rh - 1 }
				for cx := 0; cx < cw; cx++ {
					rx := if cx * 2 < rw { cx * 2 } else { rw - 1 }
					cidx := cy * cw + cx
					cu[cidx] = d_plane[ry * rw + rx]
					cdiv[cidx] = div[ry * rw + rx] * 4.0
				}
			}
			rb_gauss_seidel(mut cu, cdiv, c_interior, cw, ch, c_iters)
			for ry := 1; ry < rh - 1; ry++ {
				for rx := 1; rx < rw - 1; rx++ {
					idx := ry * rw + rx
					if interior[idx] {
						cx := if rx / 2 < cw { rx / 2 } else { cw - 1 }
						cy := if ry / 2 < ch { ry / 2 } else { ch - 1 }
						u[idx] = cu[cy * cw + cx]
					}
				}
			}
		}
		rb_gauss_seidel(mut u, div, interior, rw, rh, f_iters)
		for ry := 0; ry < rh; ry++ {
			gy := y0 + ry
			for rx := 0; rx < rw; rx++ {
				ridx := ry * rw + rx
				if interior[ridx] {
					gx := x0 + rx
					out[(gy * w + gx) * dst.channels + c] = linear_to_srgb_u8(u[ridx])
				}
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: dst.channels
		mime:     dst.mime
	}
}

fn build_sat_f64(vals []f64, w int, h int) []f64 {
	sw := w + 1
	mut sat := []f64{len: sw * (h + 1)}
	for y := 0; y < h; y++ {
		mut row_sum := 0.0
		srow := (y + 1) * sw
		prow := y * sw
		vrow := y * w
		for x := 0; x < w; x++ {
			row_sum += vals[vrow + x]
			sat[srow + x + 1] = sat[prow + x + 1] + row_sum
		}
	}
	return sat
}

@[inline]
fn sat_rect_sum(sat []f64, sw int, x0 int, y0 int, x1 int, y1 int) f64 {
	return sat[(y1 + 1) * sw + (x1 + 1)] - sat[y0 * sw + (x1 + 1)] - sat[(y1 + 1) * sw + x0] +
		sat[y0 * sw + x0]
}

// flatten_shadows_integral normalizes uneven illumination via an O(1)-per-pixel f64 summed-area table.
pub fn flatten_shadows_integral(img &core.DecodedPixels, win_size int, black_clip f32, white_clip f32) !core.DecodedPixels {
	validate_postproc_img(img, 'flatten_shadows')!
	w := img.width
	h := img.height
	n := w * h
	mut ws := if win_size < 3 { 3 } else { win_size }
	if (ws & 1) == 0 {
		ws++
	}
	max_ws := 2 * (if w > h { w } else { h }) + 1
	if ws > max_ws {
		ws = max_ws
	}
	half := ws / 2
	bc := f64(clamp_f32_01(black_clip))
	wc := if white_clip <= black_clip || math.is_nan(f64(white_clip)) {
		1.0
	} else {
		f64(clamp_f32_01(white_clip))
	}
	inv_span := if wc - bc > 1e-6 { 1.0 / (wc - bc) } else { 1.0 }
	mut luma := []f64{len: n}
	for i := 0; i < n; i++ {
		off := i * img.channels
		luma[i] = luma_f64_rgb(f64(img.pixels[off]) / 255.0, f64(img.pixels[off + 1]) / 255.0,
			f64(img.pixels[off + 2]) / 255.0)
	}
	sat := build_sat_f64(luma, w, h)
	sw := w + 1
	mut out := []u8{len: n * img.channels}
	for y := 0; y < h; y++ {
		y0 := if y - half > 0 { y - half } else { 0 }
		y1 := if y + half < h { y + half } else { h - 1 }
		for x := 0; x < w; x++ {
			x0 := if x - half > 0 { x - half } else { 0 }
			x1 := if x + half < w { x + half } else { w - 1 }
			cnt := f64((x1 - x0 + 1) * (y1 - y0 + 1))
			mean := sat_rect_sum(sat, sw, x0, y0, x1, y1) / cnt
			bg_est := if mean > comp_bg_floor { mean } else { comp_bg_floor }
			idx := y * w + x
			off := idx * img.channels
			for c := 0; c < 3; c++ {
				ratio := (f64(img.pixels[off + c]) / 255.0) / bg_est
				norm := clamp_f64_01((ratio - bc) * inv_span)
				out[off + c] = core.clamp_u8_f64(norm * 255.0)
			}
			if img.channels == 4 {
				out[off + 3] = img.pixels[off + 3]
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: img.channels
		mime:     img.mime
	}
}

// apply_adaptive_threshold_integral binarizes img using an f64 summed-area table in ratio or variance-adaptive mode.
pub fn apply_adaptive_threshold_integral(img &core.DecodedPixels, win_size int, k f32, variance_mode bool, invert bool) !core.DecodedPixels {
	validate_postproc_img(img, 'adaptive_threshold')!
	w := img.width
	h := img.height
	n := w * h
	mut ws := if win_size < 3 { 3 } else { win_size }
	if (ws & 1) == 0 {
		ws++
	}
	max_ws := 2 * (if w > h { w } else { h }) + 1
	if ws > max_ws {
		ws = max_ws
	}
	half := ws / 2
	kf := if math.is_nan(f64(k)) { 0.15 } else { f64(k) }
	mut luma := []f64{len: n}
	mut luma_sq := []f64{}
	if variance_mode {
		luma_sq = []f64{len: n}
	}
	for i := 0; i < n; i++ {
		off := i * img.channels
		l := luma_f64_rgb(f64(img.pixels[off]) / 255.0, f64(img.pixels[off + 1]) / 255.0,
			f64(img.pixels[off + 2]) / 255.0)
		luma[i] = l
		if variance_mode {
			luma_sq[i] = l * l
		}
	}
	sat := build_sat_f64(luma, w, h)
	sat_sq := if variance_mode { build_sat_f64(luma_sq, w, h) } else { []f64{} }
	sw := w + 1
	mut out := []u8{len: n * img.channels}
	for y := 0; y < h; y++ {
		y0 := if y - half > 0 { y - half } else { 0 }
		y1 := if y + half < h { y + half } else { h - 1 }
		for x := 0; x < w; x++ {
			x0 := if x - half > 0 { x - half } else { 0 }
			x1 := if x + half < w { x + half } else { w - 1 }
			cnt := f64((x1 - x0 + 1) * (y1 - y0 + 1))
			mean := sat_rect_sum(sat, sw, x0, y0, x1, y1) / cnt
			thr := if variance_mode {
				mut var_v := sat_rect_sum(sat_sq, sw, x0, y0, x1, y1) / cnt - mean * mean
				if var_v < 0.0 || math.is_nan(var_v) {
					var_v = 0.0
				}
				std_v := math.sqrt(var_v)
				mean * (1.0 + kf * (std_v / 0.5 - 1.0))
			} else {
				mean * (1.0 - kf)
			}
			idx := y * w + x
			is_dark := luma[idx] < thr
			val := if (is_dark && !invert) || (!is_dark && invert) { u8(0) } else { u8(255) }
			off := idx * img.channels
			out[off] = val
			out[off + 1] = val
			out[off + 2] = val
			if img.channels == 4 {
				out[off + 3] = img.pixels[off + 3]
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: img.channels
		mime:     img.mime
	}
}

// apply_clarity adjusts local contrast weighted by the midtone curve 4*L*(1-L).
pub fn apply_clarity(img &core.DecodedPixels, amount f32, radius int) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_clarity')!
	if math.is_nan(f64(amount)) || math.is_inf(f64(amount), 0) {
		return error('apply_clarity: amount=${amount} must be finite')
	}
	if amount == 0.0 {
		return clone_decoded(img)
	}
	w := img.width
	h := img.height
	n := w * h
	r := if radius <= 0 {
		8
	} else if radius > 128 {
		128
	} else {
		radius
	}
	mut luma := []f64{len: n}
	for i := 0; i < n; i++ {
		off := i * img.channels
		luma[i] = luma_f64_rgb(f64(img.pixels[off]) / 255.0, f64(img.pixels[off + 1]) / 255.0,
			f64(img.pixels[off + 2]) / 255.0)
	}
	blur := box_mean_f64(box_mean_f64(luma, w, h, r), w, h, r)
	amt := core.clamp_f64(f64(amount), -2.0, 2.0)
	mut out := []u8{len: n * img.channels}
	for i := 0; i < n; i++ {
		l := luma[i]
		w_mid := clamp_f64_01(4.0 * l * (1.0 - l))
		delta := amt * w_mid * (l - blur[i])
		off := i * img.channels
		for c := 0; c < 3; c++ {
			v := clamp_f64_01(f64(img.pixels[off + c]) / 255.0 + delta)
			out[off + c] = core.clamp_u8_f64(v * 255.0)
		}
		if img.channels == 4 {
			out[off + 3] = img.pixels[off + 3]
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: img.channels
		mime:     img.mime
	}
}

fn patch_min_f32(src []f32, w int, h int, radius int) []f32 {
	if radius <= 0 {
		return src.clone()
	}
	n := w * h
	mut horiz := []f32{len: n}
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			x0 := if x - radius > 0 { x - radius } else { 0 }
			x1 := if x + radius < w { x + radius } else { w - 1 }
			mut m := src[row + x0]
			for kx := x0 + 1; kx <= x1; kx++ {
				v := src[row + kx]
				if v < m {
					m = v
				}
			}
			horiz[row + x] = m
		}
	}
	mut out := []f32{len: n}
	for y := 0; y < h; y++ {
		y0 := if y - radius > 0 { y - radius } else { 0 }
		y1 := if y + radius < h { y + radius } else { h - 1 }
		for x := 0; x < w; x++ {
			mut m := horiz[y0 * w + x]
			for ky := y0 + 1; ky <= y1; ky++ {
				v := horiz[ky * w + x]
				if v < m {
					m = v
				}
			}
			out[y * w + x] = m
		}
	}
	return out
}

// apply_dehaze reduces atmospheric haze using dark-channel patch min, top 0.1% airlight, and transmission floor t0.
pub fn apply_dehaze(img &core.DecodedPixels, strength f32, patch_radius int, t0 f32) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_dehaze')!
	if math.is_nan(f64(strength)) || math.is_inf(f64(strength), 0) {
		return error('apply_dehaze: strength=${strength} must be finite')
	}
	if math.is_nan(f64(t0)) || math.is_inf(f64(t0), 0) {
		return error('apply_dehaze: t0=${t0} must be finite')
	}
	if strength <= 0.0 {
		return clone_decoded(img)
	}
	w := img.width
	h := img.height
	n := w * h
	st := clamp_f32_01(strength)
	pr := if patch_radius <= 0 {
		7
	} else if patch_radius > 64 {
		64
	} else {
		patch_radius
	}
	min_t := if t0 <= 0.0 {
		f32(0.1)
	} else if t0 < 0.001 {
		f32(0.001)
	} else if t0 > 0.999 {
		f32(0.999)
	} else {
		t0
	}
	mut min_c := []f32{len: n}
	for i := 0; i < n; i++ {
		off := i * img.channels
		r := f32(img.pixels[off]) / 255.0
		g := f32(img.pixels[off + 1]) / 255.0
		b := f32(img.pixels[off + 2]) / 255.0
		mut m := if r < g { r } else { g }
		if b < m {
			m = b
		}
		min_c[i] = m
	}
	dark := patch_min_f32(min_c, w, h, pr)
	// Histogram over quantized dark-channel values finds the top 0.1% threshold in O(N).
	mut hist := [256]int{}
	for i := 0; i < n; i++ {
		bin := int(core.clamp_u8_f64(f64(dark[i]) * 255.0))
		hist[bin]++
	}
	mut top_k := n / 1000
	if top_k < 1 {
		top_k = 1
	}
	mut accum := 0
	mut thr_bin := 0
	for b := 255; b >= 0; b-- {
		accum += hist[b]
		if accum >= top_k {
			thr_bin = b
			break
		}
	}
	thr := f32(thr_bin) / 255.0
	mut best_luma := f32(-1.0)
	mut air := [f32(1.0), 1.0, 1.0]!
	for i := 0; i < n; i++ {
		if dark[i] >= thr {
			off := i * img.channels
			r := f32(img.pixels[off]) / 255.0
			g := f32(img.pixels[off + 1]) / 255.0
			b := f32(img.pixels[off + 2]) / 255.0
			l := 0.2126 * r + 0.7152 * g + 0.0722 * b
			if l > best_luma {
				best_luma = l
				air[0] = if r > comp_airlight_floor { r } else { comp_airlight_floor }
				air[1] = if g > comp_airlight_floor { g } else { comp_airlight_floor }
				air[2] = if b > comp_airlight_floor { b } else { comp_airlight_floor }
			}
		}
	}
	mut min_norm := []f32{len: n}
	for i := 0; i < n; i++ {
		off := i * img.channels
		r := (f32(img.pixels[off]) / 255.0) / air[0]
		g := (f32(img.pixels[off + 1]) / 255.0) / air[1]
		b := (f32(img.pixels[off + 2]) / 255.0) / air[2]
		mut m := if r < g { r } else { g }
		if b < m {
			m = b
		}
		min_norm[i] = m
	}
	dark_norm := patch_min_f32(min_norm, w, h, pr)
	mut out := []u8{len: n * img.channels}
	for i := 0; i < n; i++ {
		mut t := f32(1.0) - st * dark_norm[i]
		if t < min_t {
			t = min_t
		}
		if t > 1.0 {
			t = 1.0
		}
		off := i * img.channels
		for c := 0; c < 3; c++ {
			v := (f32(img.pixels[off + c]) / 255.0 - air[c]) / t + air[c]
			out[off + c] = f32_01_to_u8(v)
		}
		if img.channels == 4 {
			out[off + 3] = img.pixels[off + 3]
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: img.channels
		mime:     img.mime
	}
}
