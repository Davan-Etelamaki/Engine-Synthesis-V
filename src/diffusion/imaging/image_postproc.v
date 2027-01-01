module imaging

import math
import diffusion.core

const max_postproc_dim = 8192
const max_postproc_pixels = i64(8192) * 8192

pub fn validate_postproc_img(img &core.DecodedPixels, label string) ! {
	if img == unsafe { nil } {
		return error('${label}: image must be non-nil')
	}
	if img.width <= 0 || img.height <= 0 || img.width > max_postproc_dim
		|| img.height > max_postproc_dim {
		return error('${label}: invalid image dims ${img.width}x${img.height} (expected [1, ${max_postproc_dim}])')
	}
	if i64(img.width) * i64(img.height) > max_postproc_pixels {
		return error('${label}: image pixel count exceeds ${max_postproc_pixels}')
	}
	if img.channels != 3 && img.channels != 4 {
		return error('${label}: unsupported channels=${img.channels} (expected 3 or 4)')
	}
	expected := i64(img.width) * i64(img.height) * i64(img.channels)
	if i64(img.pixels.len) != expected {
		return error('${label}: pixel length mismatch (${img.pixels.len} vs ${expected})')
	}
}

fn validate_postproc_dst(dst_w int, dst_h int, label string) ! {
	if dst_w <= 0 || dst_h <= 0 || dst_w > max_postproc_dim || dst_h > max_postproc_dim {
		return error('${label}: invalid target dims ${dst_w}x${dst_h} (expected [1, ${max_postproc_dim}])')
	}
	if i64(dst_w) * i64(dst_h) > max_postproc_pixels {
		return error('${label}: target pixel count exceeds ${max_postproc_pixels}')
	}
}

fn clone_decoded(img &core.DecodedPixels) core.DecodedPixels {
	return core.DecodedPixels{
		pixels:   img.pixels.clone()
		width:    img.width
		height:   img.height
		channels: img.channels
		mime:     img.mime
	}
}

fn sinc_f64(x f64) f64 {
	ax := math.abs(x)
	if ax < 1e-12 {
		return 1.0
	}
	px := math.pi * x
	return math.sin(px) / px
}

fn lanczos3_kernel(x f64) f64 {
	if math.abs(x) >= 3.0 {
		return 0.0
	}
	return sinc_f64(x) * sinc_f64(x / 3.0)
}

fn catmull_rom_kernel(x f64) f64 {
	t := math.abs(x)
	if t >= 2.0 {
		return 0.0
	}
	if t <= 1.0 {
		return (1.5 * t - 2.5) * t * t + 1.0
	}
	return ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0
}

struct ResampleTap {
	start   int
	weights []f64
}

fn build_resample_taps(src_len int, dst_len int, radius f64, is_lanczos bool) []ResampleTap {
	scale := f64(src_len) / f64(dst_len)
	filter_scale := if scale > 1.0 { scale } else { 1.0 }
	support := radius * filter_scale
	inv_fs := 1.0 / filter_scale
	mut taps := []ResampleTap{cap: dst_len}
	for i := 0; i < dst_len; i++ {
		center := (f64(i) + 0.5) * scale - 0.5
		left := int(math.ceil(center - support))
		right := int(math.floor(center + support))
		mut lo := if left < 0 { 0 } else { left }
		mut hi := if right >= src_len { src_len - 1 } else { right }
		if hi < lo {
			c_idx := int(math.max(0.0, math.min(f64(src_len - 1), math.round(center))))
			lo = c_idx
			hi = c_idx
		}
		count := hi - lo + 1
		mut ws := []f64{len: count}
		mut sum := 0.0
		for k := 0; k < count; k++ {
			d := (f64(lo + k) - center) * inv_fs
			w := if is_lanczos { lanczos3_kernel(d) } else { catmull_rom_kernel(d) }
			ws[k] = w
			sum += w
		}
		if math.abs(sum) > 1e-12 {
			inv_sum := 1.0 / sum
			for k := 0; k < count; k++ {
				ws[k] *= inv_sum
			}
		} else {
			ws[count / 2] = 1.0
		}
		taps << ResampleTap{
			start:   lo
			weights: ws
		}
	}
	return taps
}

fn is_flat_pixels(img &core.DecodedPixels) bool {
	ch := img.channels
	n_px := img.width * img.height
	for i := 1; i < n_px; i++ {
		base := i * ch
		for c := 0; c < ch; c++ {
			if img.pixels[base + c] != img.pixels[c] {
				return false
			}
		}
	}
	return true
}

fn resize_separable(img &core.DecodedPixels, dst_w int, dst_h int, radius f64, is_lanczos bool, label string) !core.DecodedPixels {
	validate_postproc_img(img, label)!
	validate_postproc_dst(dst_w, dst_h, label)!
	if img.width == dst_w && img.height == dst_h {
		return clone_decoded(img)
	}
	ch := img.channels
	if is_flat_pixels(img) {
		mut flat_out := []u8{len: dst_w * dst_h * ch}
		for i := 0; i < dst_w * dst_h; i++ {
			for c := 0; c < ch; c++ {
				flat_out[i * ch + c] = img.pixels[c]
			}
		}
		return core.DecodedPixels{ pixels: flat_out, width: dst_w, height: dst_h, channels: ch, mime: img.mime }
	}
	lin_lut := srgb_u8_to_linear_lut()
	has_alpha := ch == 4
	x_taps := build_resample_taps(img.width, dst_w, radius, is_lanczos)
	y_taps := build_resample_taps(img.height, dst_h, radius, is_lanczos)
	// Horizontal pass in premultiplied linear light into f32 intermediate (dst_w x src_h x ch).
	mut tmp := []f32{len: dst_w * img.height * ch}
	for sy := 0; sy < img.height; sy++ {
		src_row := sy * img.width * ch
		dst_row := sy * dst_w * ch
		for dx := 0; dx < dst_w; dx++ {
			tap := x_taps[dx]
			mut acc := [4]f64{}
			for k, w in tap.weights {
				sb := src_row + (tap.start + k) * ch
				wa := if has_alpha { w * f64(img.pixels[sb + 3]) / 255.0 } else { w }
				for c := 0; c < 3; c++ {
					acc[c] += wa * f64(lin_lut[img.pixels[sb + c]])
				}
				if has_alpha {
					acc[3] += wa
				}
			}
			for c := 0; c < ch; c++ {
				tmp[dst_row + dx * ch + c] = f32(acc[c])
			}
		}
	}
	// Cache-blocked vertical pass in premultiplied linear light -> sRGB u8.
	mut out := []u8{len: dst_w * dst_h * ch}
	tile_x := 32
	for xb := 0; xb < dst_w; xb += tile_x {
		x_end := if xb + tile_x < dst_w { xb + tile_x } else { dst_w }
		for dy := 0; dy < dst_h; dy++ {
			tap := y_taps[dy]
			dst_row := dy * dst_w * ch
			for dx := xb; dx < x_end; dx++ {
				base_dst := dst_row + dx * ch
				mut acc := [4]f64{}
				for k, w in tap.weights {
					tb := ((tap.start + k) * dst_w + dx) * ch
					for c := 0; c < ch; c++ {
						acc[c] += w * f64(tmp[tb + c])
					}
				}
				if has_alpha {
					out_a := clamp_f32_01(f32(acc[3]))
					if out_a <= comp_alpha_eps {
						continue
					}
					inv_a := 1.0 / f64(out_a)
					for c := 0; c < 3; c++ {
						out[base_dst + c] = linear_to_srgb_u8(f32(acc[c] * inv_a))
					}
					out[base_dst + 3] = core.clamp_u8_f64(f64(out_a) * 255.0)
				} else {
					for c := 0; c < 3; c++ {
						out[base_dst + c] = linear_to_srgb_u8(f32(acc[c]))
					}
				}
			}
		}
	}
	return core.DecodedPixels{ pixels: out, width: dst_w, height: dst_h, channels: ch, mime: img.mime }
}

// resize_lanczos3 resamples img to dst_w x dst_h using a separable 3-lobe Lanczos filter.
pub fn resize_lanczos3(img &core.DecodedPixels, dst_w int, dst_h int) !core.DecodedPixels {
	return resize_separable(img, dst_w, dst_h, 3.0, true, 'resize_lanczos3')
}

// resize_bicubic resamples img to dst_w x dst_h using a separable Catmull-Rom bicubic filter.
pub fn resize_bicubic(img &core.DecodedPixels, dst_w int, dst_h int) !core.DecodedPixels {
	return resize_separable(img, dst_w, dst_h, 2.0, false, 'resize_bicubic')
}

fn build_gaussian_kernel_1d(radius int) []f32 {
	sigma := math.max(0.5, f64(radius) / 2.0)
	inv_two_sig2 := 1.0 / (2.0 * sigma * sigma)
	klen := radius * 2 + 1
	mut k := []f32{len: klen}
	mut sum := 0.0
	for i := -radius; i <= radius; i++ {
		w := math.exp(-f64(i * i) * inv_two_sig2)
		k[i + radius] = f32(w)
		sum += w
	}
	inv_sum := f32(1.0 / sum)
	for i := 0; i < klen; i++ {
		k[i] *= inv_sum
	}
	return k
}

fn blur_rgb_separable_f32(pixels []u8, w int, h int, ch int, radius int) []f32 {
	k := build_gaussian_kernel_1d(radius)
	mut horiz := []f32{len: w * h * 3}
	for y := 0; y < h; y++ {
		srow := y * w * ch
		drow := y * w * 3
		for x := 0; x < w; x++ {
			mut sr := f32(0.0)
			mut sg := f32(0.0)
			mut sb := f32(0.0)
			for d := -radius; d <= radius; d++ {
				sx := if x + d < 0 {
					0
				} else if x + d >= w {
					w - 1
				} else {
					x + d
				}
				wt := k[d + radius]
				base := srow + sx * ch
				sr += wt * f32(pixels[base])
				sg += wt * f32(pixels[base + 1])
				sb += wt * f32(pixels[base + 2])
			}
			dbase := drow + x * 3
			horiz[dbase] = sr
			horiz[dbase + 1] = sg
			horiz[dbase + 2] = sb
		}
	}
	mut out := []f32{len: w * h * 3}
	tile_x := 32
	for xb := 0; xb < w; xb += tile_x {
		x_end := if xb + tile_x < w { xb + tile_x } else { w }
		for y := 0; y < h; y++ {
			drow := y * w * 3
			for x := xb; x < x_end; x++ {
				mut sr := f32(0.0)
				mut sg := f32(0.0)
				mut sb := f32(0.0)
				for d := -radius; d <= radius; d++ {
					sy := if y + d < 0 {
						0
					} else if y + d >= h {
						h - 1
					} else {
						y + d
					}
					wt := k[d + radius]
					base := (sy * w + x) * 3
					sr += wt * horiz[base]
					sg += wt * horiz[base + 1]
					sb += wt * horiz[base + 2]
				}
				dbase := drow + x * 3
				out[dbase] = sr
				out[dbase + 1] = sg
				out[dbase + 2] = sb
			}
		}
	}
	return out
}

// apply_unsharp_mask applies separable Gaussian unsharp masking to RGB channels
// while preserving any alpha channel verbatim.
pub fn apply_unsharp_mask(img &core.DecodedPixels, amount f32, radius int, threshold int) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_unsharp_mask')!
	if !core.is_finite_f32(amount) || amount < 0.0 || amount > 10.0 {
		return error('apply_unsharp_mask: amount=${amount} must be finite in [0.0, 10.0]')
	}
	if radius < 1 || radius > 64 {
		return error('apply_unsharp_mask: radius=${radius} out of bounds [1, 64]')
	}
	if threshold < 0 || threshold > 255 {
		return error('apply_unsharp_mask: threshold=${threshold} out of bounds [0, 255]')
	}
	if amount == 0.0 {
		return clone_decoded(img)
	}
	blurred := blur_rgb_separable_f32(img.pixels, img.width, img.height, img.channels, radius)
	n_px := img.width * img.height
	ch := img.channels
	amt := f64(amount)
	thr := f64(threshold)
	mut out := img.pixels.clone()
	for i := 0; i < n_px; i++ {
		pb := i * ch
		bb := i * 3
		for c := 0; c < 3; c++ {
			orig := f64(img.pixels[pb + c])
			diff := orig - f64(blurred[bb + c])
			if math.abs(diff) >= thr {
				out[pb + c] = core.clamp_u8_f64(orig + amt * diff)
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    img.width
		height:   img.height
		channels: ch
		mime:     img.mime
	}
}

// apply_auto_levels stretches each RGB channel independently to [0, 255] while
// leaving constant channels and any alpha channel unchanged.
pub fn apply_auto_levels(img &core.DecodedPixels) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_auto_levels')!
	n_px := img.width * img.height
	ch := img.channels
	mut lo := [3]u8{init: 255}
	mut hi := [3]u8{}
	for i := 0; i < n_px; i++ {
		base := i * ch
		for c := 0; c < 3; c++ {
			v := img.pixels[base + c]
			if v < lo[c] {
				lo[c] = v
			}
			if v > hi[c] {
				hi[c] = v
			}
		}
	}
	mut out := img.pixels.clone()
	for c := 0; c < 3; c++ {
		span := int(hi[c]) - int(lo[c])
		if span <= 0 {
			continue
		}
		scale := 255.0 / f64(span)
		min_v := f64(lo[c])
		for i := 0; i < n_px; i++ {
			idx := i * ch + c
			out[idx] = core.clamp_u8_f64((f64(img.pixels[idx]) - min_v) * scale)
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    img.width
		height:   img.height
		channels: ch
		mime:     img.mime
	}
}

// apply_gamma applies per-channel RGB gamma correction while preserving alpha.
pub fn apply_gamma(img &core.DecodedPixels, gamma f32) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_gamma')!
	if !core.is_finite_f32(gamma) || gamma < 0.05 || gamma > 10.0 {
		return error('apply_gamma: gamma=${gamma} must be finite in [0.05, 10.0]')
	}
	if math.abs(f64(gamma) - 1.0) < 1e-6 {
		return clone_decoded(img)
	}
	inv_g := 1.0 / f64(gamma)
	mut lut := [256]u8{}
	for v := 0; v < 256; v++ {
		lut[v] = core.clamp_u8_f64(math.pow(f64(v) / 255.0, inv_g) * 255.0)
	}
	n_px := img.width * img.height
	ch := img.channels
	mut out := img.pixels.clone()
	for i := 0; i < n_px; i++ {
		base := i * ch
		out[base] = lut[img.pixels[base]]
		out[base + 1] = lut[img.pixels[base + 1]]
		out[base + 2] = lut[img.pixels[base + 2]]
	}
	return core.DecodedPixels{
		pixels:   out
		width:    img.width
		height:   img.height
		channels: ch
		mime:     img.mime
	}
}

fn channel_cdf(img &core.DecodedPixels, c int) [256]f64 {
	mut hist := [256]i64{}
	n_px := img.width * img.height
	ch := img.channels
	for i := 0; i < n_px; i++ {
		hist[img.pixels[i * ch + c]]++
	}
	mut cdf := [256]f64{}
	mut acc := i64(0)
	inv_n := 1.0 / f64(n_px)
	for v := 0; v < 256; v++ {
		acc += hist[v]
		cdf[v] = f64(acc) * inv_n
	}
	return cdf
}

// match_color_histogram matches the per-channel RGB CDF of src to ref_img blended
// by strength in [0.0, 1.0]. strength == 0.0 returns a bit-exact clone of src.
pub fn match_color_histogram(src &core.DecodedPixels, ref_img &core.DecodedPixels, strength f32) !core.DecodedPixels {
	validate_postproc_img(src, 'match_color_histogram(src)')!
	validate_postproc_img(ref_img, 'match_color_histogram(ref)')!
	if !core.is_finite_f32(strength) || strength < 0.0 || strength > 1.0 {
		return error('match_color_histogram: strength=${strength} must be finite in [0.0, 1.0]')
	}
	if strength == 0.0 {
		return core.DecodedPixels{
			pixels:   src.pixels.clone()
			width:    src.width
			height:   src.height
			channels: src.channels
			mime:     src.mime
		}
	}
	mut luts := [3][256]u8{}
	s := f64(strength)
	one_minus_s := 1.0 - s
	for c := 0; c < 3; c++ {
		src_cdf := channel_cdf(src, c)
		ref_cdf := channel_cdf(ref_img, c)
		mut r_idx := 0
		for v := 0; v < 256; v++ {
			target_p := src_cdf[v]
			for r_idx < 255 && ref_cdf[r_idx] < target_p {
				r_idx++
			}
			luts[c][v] = core.clamp_u8_f64(one_minus_s * f64(v) + s * f64(r_idx))
		}
	}
	n_px := src.width * src.height
	ch := src.channels
	mut out := src.pixels.clone()
	for i := 0; i < n_px; i++ {
		base := i * ch
		out[base] = luts[0][src.pixels[base]]
		out[base + 1] = luts[1][src.pixels[base + 1]]
		out[base + 2] = luts[2][src.pixels[base + 2]]
	}
	return core.DecodedPixels{
		pixels:   out
		width:    src.width
		height:   src.height
		channels: ch
		mime:     src.mime
	}
}

fn channel_mean_std(img &core.DecodedPixels, c int) (f64, f64) {
	n_px := img.width * img.height
	ch := img.channels
	mut sum := 0.0
	for i := 0; i < n_px; i++ {
		sum += f64(img.pixels[i * ch + c])
	}
	mean := sum / f64(n_px)
	mut var_sum := 0.0
	for i := 0; i < n_px; i++ {
		d := f64(img.pixels[i * ch + c]) - mean
		var_sum += d * d
	}
	return mean, math.sqrt(var_sum / f64(n_px))
}

// match_color_stats transfers per-channel RGB mean and standard deviation from
// ref_img onto src blended by strength in [0.0, 1.0]. strength == 0.0 is bit-exact.
pub fn match_color_stats(src &core.DecodedPixels, ref_img &core.DecodedPixels, strength f32) !core.DecodedPixels {
	validate_postproc_img(src, 'match_color_stats(src)')!
	validate_postproc_img(ref_img, 'match_color_stats(ref)')!
	if !core.is_finite_f32(strength) || strength < 0.0 || strength > 1.0 {
		return error('match_color_stats: strength=${strength} must be finite in [0.0, 1.0]')
	}
	if strength == 0.0 {
		return core.DecodedPixels{
			pixels:   src.pixels.clone()
			width:    src.width
			height:   src.height
			channels: src.channels
			mime:     src.mime
		}
	}
	s := f64(strength)
	one_minus_s := 1.0 - s
	mut out := src.pixels.clone()
	n_px := src.width * src.height
	ch := src.channels
	for c := 0; c < 3; c++ {
		s_mean, s_std := channel_mean_std(src, c)
		r_mean, r_std := channel_mean_std(ref_img, c)
		gain := if s_std < 1e-6 { 0.0 } else { r_std / s_std }
		for i := 0; i < n_px; i++ {
			idx := i * ch + c
			v := f64(src.pixels[idx])
			mapped := (v - s_mean) * gain + r_mean
			out[idx] = core.clamp_u8_f64(one_minus_s * v + s * mapped)
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    src.width
		height:   src.height
		channels: ch
		mime:     src.mime
	}
}

fn color_within_tol(pixels []u8, idx int, ref_r int, ref_g int, ref_b int, tol int) bool {
	dr := int(pixels[idx]) - ref_r
	dg := int(pixels[idx + 1]) - ref_g
	db := int(pixels[idx + 2]) - ref_b
	adr := if dr < 0 { -dr } else { dr }
	adg := if dg < 0 { -dg } else { dg }
	adb := if db < 0 { -db } else { db }
	return adr <= tol && adg <= tol && adb <= tol
}

fn sample_border_median_rgb(img &core.DecodedPixels) (int, int, int) {
	w := img.width
	h := img.height
	ch := img.channels
	mut hist_r := [256]int{}
	mut hist_g := [256]int{}
	mut hist_b := [256]int{}
	mut count := 0
	for x := 0; x < w; x++ {
		top := x * ch
		hist_r[img.pixels[top]]++
		hist_g[img.pixels[top + 1]]++
		hist_b[img.pixels[top + 2]]++
		count++
		if h > 1 {
			bot := ((h - 1) * w + x) * ch
			hist_r[img.pixels[bot]]++
			hist_g[img.pixels[bot + 1]]++
			hist_b[img.pixels[bot + 2]]++
			count++
		}
	}
	for y := 1; y < h - 1; y++ {
		left := (y * w) * ch
		hist_r[img.pixels[left]]++
		hist_g[img.pixels[left + 1]]++
		hist_b[img.pixels[left + 2]]++
		count++
		if w > 1 {
			right := (y * w + (w - 1)) * ch
			hist_r[img.pixels[right]]++
			hist_g[img.pixels[right + 1]]++
			hist_b[img.pixels[right + 2]]++
			count++
		}
	}
	half := count / 2
	mut mr := 0
	mut mg := 0
	mut mb := 0
	mut acc := 0
	for v := 0; v < 256; v++ {
		acc += hist_r[v]
		if acc > half {
			mr = v
			break
		}
	}
	acc = 0
	for v := 0; v < 256; v++ {
		acc += hist_g[v]
		if acc > half {
			mg = v
			break
		}
	}
	acc = 0
	for v := 0; v < 256; v++ {
		acc += hist_b[v]
		if acc > half {
			mb = v
			break
		}
	}
	return mr, mg, mb
}

// O(W*H) separable sliding-window box blur on [0, 1] mask using prefix sums.
fn box_blur_mask_f64(mask []f64, w int, h int, radius int) []f64 {
	if radius <= 0 {
		return mask.clone()
	}
	mut horiz := []f64{len: w * h}
	mut row_ps := []f64{len: w + 1}
	for y := 0; y < h; y++ {
		row := y * w
		row_ps[0] = 0.0
		for x := 0; x < w; x++ {
			row_ps[x + 1] = row_ps[x] + mask[row + x]
		}
		for x := 0; x < w; x++ {
			lo := if x - radius > 0 { x - radius } else { 0 }
			hi := if x + radius < w - 1 { x + radius } else { w - 1 }
			horiz[row + x] = (row_ps[hi + 1] - row_ps[lo]) / f64(hi - lo + 1)
		}
	}
	mut out := []f64{len: w * h}
	mut col_ps := []f64{len: h + 1}
	for x := 0; x < w; x++ {
		col_ps[0] = 0.0
		for y := 0; y < h; y++ {
			col_ps[y + 1] = col_ps[y] + horiz[y * w + x]
		}
		for y := 0; y < h; y++ {
			lo := if y - radius > 0 { y - radius } else { 0 }
			hi := if y + radius < h - 1 { y + radius } else { h - 1 }
			out[y * w + x] = (col_ps[hi + 1] - col_ps[lo]) / f64(hi - lo + 1)
		}
	}
	return out
}

// extract_foreground_alpha performs classical border-seeded iterative BFS flood
// fill against the border median RGB color and applies optional edge feathering.
// Returns an RGBA image with alpha=0 on border background and alpha=255 on interior subject.
pub fn extract_foreground_alpha(img &core.DecodedPixels, tolerance int, feather_px int) !core.DecodedPixels {
	validate_postproc_img(img, 'extract_foreground_alpha')!
	if tolerance < 0 || tolerance > 255 {
		return error('extract_foreground_alpha: tolerance=${tolerance} out of bounds [0, 255]')
	}
	if feather_px < 0 || feather_px > 64 {
		return error('extract_foreground_alpha: feather_px=${feather_px} out of bounds [0, 64]')
	}
	w := img.width
	h := img.height
	ch := img.channels
	n_px := w * h
	bg_r, bg_g, bg_b := sample_border_median_rgb(img)
	mut is_bg := []bool{len: n_px}
	mut queue := []int{cap: (w + h) * 4}

	// Seed BFS from all 4 border edges matching the median border color.
	for x := 0; x < w; x++ {
		top_p := x
		if !is_bg[top_p] && color_within_tol(img.pixels, top_p * ch, bg_r, bg_g, bg_b, tolerance) {
			is_bg[top_p] = true
			queue << top_p
		}
		if h > 1 {
			bot_p := (h - 1) * w + x
			if !is_bg[bot_p] && color_within_tol(img.pixels, bot_p * ch, bg_r, bg_g, bg_b, tolerance) {
				is_bg[bot_p] = true
				queue << bot_p
			}
		}
	}
	for y := 1; y < h - 1; y++ {
		left_p := y * w
		if !is_bg[left_p] && color_within_tol(img.pixels, left_p * ch, bg_r, bg_g, bg_b, tolerance) {
			is_bg[left_p] = true
			queue << left_p
		}
		if w > 1 {
			right_p := y * w + (w - 1)
			if !is_bg[right_p] && color_within_tol(img.pixels, right_p * ch, bg_r, bg_g, bg_b, tolerance) {
				is_bg[right_p] = true
				queue << right_p
			}
		}
	}

	// 4-connected iterative BFS flood fill.
	mut head := 0
	for head < queue.len {
		p := queue[head]
		head++
		cy := p / w
		cx := p % w
		if cx > 0 {
			np := p - 1
			if !is_bg[np] && color_within_tol(img.pixels, np * ch, bg_r, bg_g, bg_b, tolerance) {
				is_bg[np] = true
				queue << np
			}
		}
		if cx + 1 < w {
			np := p + 1
			if !is_bg[np] && color_within_tol(img.pixels, np * ch, bg_r, bg_g, bg_b, tolerance) {
				is_bg[np] = true
				queue << np
			}
		}
		if cy > 0 {
			np := p - w
			if !is_bg[np] && color_within_tol(img.pixels, np * ch, bg_r, bg_g, bg_b, tolerance) {
				is_bg[np] = true
				queue << np
			}
		}
		if cy + 1 < h {
			np := p + w
			if !is_bg[np] && color_within_tol(img.pixels, np * ch, bg_r, bg_g, bg_b, tolerance) {
				is_bg[np] = true
				queue << np
			}
		}
	}

	mut alpha_mask := []f64{len: n_px, init: 1.0}
	for i := 0; i < n_px; i++ {
		if is_bg[i] {
			alpha_mask[i] = 0.0
		}
	}
	if feather_px > 0 {
		alpha_mask = box_blur_mask_f64(alpha_mask, w, h, feather_px)
	}
	mut out := []u8{len: n_px * 4}
	for i := 0; i < n_px; i++ {
		sb := i * ch
		db := i * 4
		out[db] = img.pixels[sb]
		out[db + 1] = img.pixels[sb + 1]
		out[db + 2] = img.pixels[sb + 2]
		existing_a := if ch == 4 { f64(img.pixels[sb + 3]) / 255.0 } else { 1.0 }
		out[db + 3] = core.clamp_u8_f64(alpha_mask[i] * existing_a * 255.0)
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
}

const lanczos3_lut_size = 24
const lanczos3_lut_25 = [
	1.00000000,
	0.97171479,
	0.89006705,
	0.76421222,
	0.60792710,
	0.43764699,
	0.27018982,
	0.12053460,
	0.0,
	-0.08491247,
	-0.13287102,
	-0.14726516,
	-0.13509491,
	-0.10543837,
	-0.06779134,
	-0.03056849,
	0.0,
	0.02043666,
	0.03002109,
	0.03030796,
	0.02431708,
	0.01559617,
	0.00735593,
	0.00183689,
	0.0,
]!

@[inline]
fn lanczos3_lut_sample(x f64) f64 {
	if math.is_nan(x) || math.is_inf(x, 0) {
		return 0.0
	}
	ax := math.abs(x)
	if ax >= 3.0 {
		return 0.0
	}
	pos := ax * (f64(lanczos3_lut_size) / 3.0)
	idx := int(pos)
	if idx >= lanczos3_lut_size {
		return 0.0
	}
	t := pos - f64(idx)
	p0 := if idx == 0 { lanczos3_lut_25[1] } else { lanczos3_lut_25[idx - 1] }
	p1 := lanczos3_lut_25[idx]
	p2 := lanczos3_lut_25[idx + 1]
	p3 := if idx + 2 <= lanczos3_lut_size { lanczos3_lut_25[idx + 2] } else { 0.0 }
	return 0.5 * (2.0 * p1 + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t +
		(-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
}

// rotate_and_zoom_lanczos3 applies a centered zoom and rotation around the image
// midpoint (preserving dimensions) with lossless 180/square +/-90 permutation, edge-clamped
// integer +/-90 for even (w-h), and cached Lanczos3 resampling otherwise.
pub fn rotate_and_zoom_lanczos3(img &core.DecodedPixels, zoom f32, deg f32) !core.DecodedPixels {
	validate_postproc_img(img, 'rotate_and_zoom_lanczos3')!
	if !core.is_finite_f32(zoom) || zoom < 0.5 || zoom > 4.0 {
		return error('rotate_and_zoom_lanczos3: zoom=${zoom} must be finite in [0.5, 4.0]')
	}
	if !core.is_finite_f32(deg) || deg < -180.0 || deg > 180.0 {
		return error('rotate_and_zoom_lanczos3: deg=${deg} must be finite in [-180.0, 180.0]')
	}
	w := img.width
	h := img.height
	ch := img.channels
	if math.abs(f64(zoom) - 1.0) < 1e-6 {
		if math.abs(f64(deg)) < 1e-6 {
			return clone_decoded(img)
		}
		is_180 := math.abs(math.abs(f64(deg)) - 180.0) < 1e-6
		is_p90 := math.abs(f64(deg) - 90.0) < 1e-6
		is_m90 := math.abs(f64(deg) + 90.0) < 1e-6
		// Lossless bijection for 180 (all dims) and square +/-90; even (w-h) uses exact integer edge-clamp.
		if is_180 || ((is_p90 || is_m90) && ((w - h) % 2 == 0)) {
			mut out := []u8{len: w * h * ch}
			for dy := 0; dy < h; dy++ {
				for dx := 0; dx < w; dx++ {
					mut sx_i := dx
					mut sy_i := dy
					if is_180 {
						sx_i = w - 1 - dx
						sy_i = h - 1 - dy
					} else if is_p90 {
						sx_i = dy + (w - h) / 2
						sy_i = (w + h - 2) / 2 - dx
					} else {
						sx_i = (w + h - 2) / 2 - dy
						sy_i = dx + (h - w) / 2
					}
					sx_i = core.clamp_i(sx_i, 0, w - 1)
					sy_i = core.clamp_i(sy_i, 0, h - 1)
					db := (dy * w + dx) * ch
					sb := (sy_i * w + sx_i) * ch
					for c := 0; c < ch; c++ {
						out[db + c] = img.pixels[sb + c]
					}
				}
			}
			return core.DecodedPixels{
				pixels:   out
				width:    w
				height:   h
				channels: ch
				mime:     img.mime
			}
		}
	}
	cx := (f64(w) - 1.0) * 0.5
	cy := (f64(h) - 1.0) * 0.5
	inv_z := 1.0 / f64(zoom)
	// Scale filter support when zooming out (zoom < 1.0) to prevent aliasing.
	filter_scale := if zoom < 1.0 { inv_z } else { 1.0 }
	inv_filter_scale := 1.0 / filter_scale
	support := 3.0 * filter_scale
	half_taps := int(math.ceil(support))
	rad := -f64(deg) * math.pi / 180.0
	cos_a := math.cos(rad)
	sin_a := math.sin(rad)
	has_alpha := ch == 4
	lin_lut := if has_alpha { srgb_u8_to_linear_lut() } else { []f32{} }
	mut wx := []f64{len: half_taps * 2 + 1}
	mut wy := []f64{len: half_taps * 2 + 1}
	mut out := []u8{len: w * h * ch}
	for dy := 0; dy < h; dy++ {
		ry := f64(dy) - cy
		for dx := 0; dx < w; dx++ {
			rx := f64(dx) - cx
			sx := (rx * cos_a - ry * sin_a) * inv_z + cx
			sy := (rx * sin_a + ry * cos_a) * inv_z + cy
			x_start := int(math.floor(sx)) - half_taps + 1
			y_start := int(math.floor(sy)) - half_taps + 1
			ntaps := half_taps * 2
			mut swx := 0.0
			mut swy := 0.0
			for k := 0; k < ntaps; k++ {
				vx := lanczos3_lut_sample((f64(x_start + k) - sx) * inv_filter_scale)
				vy := lanczos3_lut_sample((f64(y_start + k) - sy) * inv_filter_scale)
				wx[k] = vx
				wy[k] = vy
				swx += vx
				swy += vy
			}
			dbase := (dy * w + dx) * ch
			if math.abs(swx) < 1e-12 || math.abs(swy) < 1e-12 {
				cx_i := int(math.max(0.0, math.min(f64(w - 1), math.round(sx))))
				cy_i := int(math.max(0.0, math.min(f64(h - 1), math.round(sy))))
				sbase := (cy_i * w + cx_i) * ch
				for c := 0; c < ch; c++ {
					out[dbase + c] = img.pixels[sbase + c]
				}
				continue
			}
			inv_sw := 1.0 / (swx * swy)
			if has_alpha {
				mut acc := [4]f64{}
				for ky := 0; ky < ntaps; ky++ {
					py := core.clamp_i(y_start + ky, 0, h - 1)
					w_y := wy[ky]
					row := py * w * 4
					for kx := 0; kx < ntaps; kx++ {
						px := core.clamp_i(x_start + kx, 0, w - 1)
						sb := row + px * 4
						wa := w_y * wx[kx] * f64(img.pixels[sb + 3]) / 255.0
						acc[0] += wa * f64(lin_lut[img.pixels[sb]])
						acc[1] += wa * f64(lin_lut[img.pixels[sb + 1]])
						acc[2] += wa * f64(lin_lut[img.pixels[sb + 2]])
						acc[3] += wa
					}
				}
				out_a := clamp_f32_01(f32(acc[3] * inv_sw))
				out_a_u8 := core.clamp_u8_f64(f64(out_a) * 255.0)
				if out_a_u8 == 0 {
					continue
				}
				inv_a := 1.0 / f64(out_a)
				out[dbase] = linear_to_srgb_u8(f32(acc[0] * inv_sw * inv_a))
				out[dbase + 1] = linear_to_srgb_u8(f32(acc[1] * inv_sw * inv_a))
				out[dbase + 2] = linear_to_srgb_u8(f32(acc[2] * inv_sw * inv_a))
				out[dbase + 3] = out_a_u8
				continue
			}
			for c := 0; c < ch; c++ {
				mut acc := 0.0
				for ky := 0; ky < ntaps; ky++ {
					py := core.clamp_i(y_start + ky, 0, h - 1)
					w_y := wy[ky]
					row := py * w * ch
					for kx := 0; kx < ntaps; kx++ {
						px := core.clamp_i(x_start + kx, 0, w - 1)
						acc += w_y * wx[kx] * f64(img.pixels[row + px * ch + c])
					}
				}
				out[dbase + c] = core.clamp_u8_f64(acc * inv_sw)
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: ch
		mime:     img.mime
	}
}

fn mat3_mul(a [3][3]f64, b [3][3]f64) [3][3]f64 {
	mut c := [3][3]f64{}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
		}
	}
	return c
}

fn mat3_sym(a [3][3]f64) [3][3]f64 {
	mut s := [3][3]f64{}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			s[i][j] = 0.5 * (a[i][j] + a[j][i])
		}
	}
	return s
}

// sym3_eigen computes eigenvalues and orthonormal eigenvectors (columns of v)
// of a real 3x3 symmetric matrix via cyclic Jacobi rotations.
fn sym3_eigen(mat [3][3]f64) ([3]f64, [3][3]f64) {
	mut a := mat3_sym(mat)
	mut v := [
		[1.0, 0.0, 0.0]!,
		[0.0, 1.0, 0.0]!,
		[0.0, 0.0, 1.0]!,
	]!
	pairs := [[0, 1]!, [0, 2]!, [1, 2]!]!
	for _ in 0 .. 32 {
		mut max_off := 0.0
		for pair in pairs {
			p := pair[0]
			q := pair[1]
			apq := a[p][q]
			if math.abs(apq) > max_off {
				max_off = math.abs(apq)
			}
			if math.abs(apq) < 1e-14 {
				continue
			}
			app := a[p][p]
			aqq := a[q][q]
			tau := (aqq - app) / (2.0 * apq)
			t := if tau >= 0.0 {
				1.0 / (tau + math.sqrt(1.0 + tau * tau))
			} else {
				-1.0 / (-tau + math.sqrt(1.0 + tau * tau))
			}
			c := 1.0 / math.sqrt(1.0 + t * t)
			s := t * c
			a[p][p] = app - t * apq
			a[q][q] = aqq + t * apq
			a[p][q] = 0.0
			a[q][p] = 0.0
			for r := 0; r < 3; r++ {
				if r != p && r != q {
					arp := a[r][p]
					arq := a[r][q]
					a[r][p] = c * arp - s * arq
					a[p][r] = a[r][p]
					a[r][q] = s * arp + c * arq
					a[q][r] = a[r][q]
				}
			}
			for r := 0; r < 3; r++ {
				vrp := v[r][p]
				vrq := v[r][q]
				v[r][p] = c * vrp - s * vrq
				v[r][q] = s * vrp + c * vrq
			}
		}
		if max_off < 1e-14 {
			break
		}
	}
	return [a[0][0], a[1][1], a[2][2]]!, v
}

fn sym3_pow(mat [3][3]f64, power f64, eps f64) [3][3]f64 {
	evals, v := sym3_eigen(mat)
	mut d := [3]f64{}
	for k := 0; k < 3; k++ {
		ev := if evals[k] > eps { evals[k] } else { eps }
		d[k] = math.pow(ev, power)
	}
	mut out := [3][3]f64{}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			out[i][j] = v[i][0] * d[0] * v[j][0] + v[i][1] * d[1] * v[j][1]
				+ v[i][2] * d[2] * v[j][2]
		}
	}
	return out
}

fn rgb_mean_cov(img &core.DecodedPixels) ([3]f64, [3][3]f64) {
	n_px := img.width * img.height
	ch := img.channels
	inv_n := 1.0 / f64(n_px)
	mut mu := [3]f64{}
	for i := 0; i < n_px; i++ {
		base := i * ch
		mu[0] += f64(img.pixels[base]) / 255.0
		mu[1] += f64(img.pixels[base + 1]) / 255.0
		mu[2] += f64(img.pixels[base + 2]) / 255.0
	}
	mu[0] *= inv_n
	mu[1] *= inv_n
	mu[2] *= inv_n
	mut cov := [3][3]f64{}
	for i := 0; i < n_px; i++ {
		base := i * ch
		dr := f64(img.pixels[base]) / 255.0 - mu[0]
		dg := f64(img.pixels[base + 1]) / 255.0 - mu[1]
		db := f64(img.pixels[base + 2]) / 255.0 - mu[2]
		cov[0][0] += dr * dr
		cov[0][1] += dr * dg
		cov[0][2] += dr * db
		cov[1][1] += dg * dg
		cov[1][2] += dg * db
		cov[2][2] += db * db
	}
	cov[0][0] *= inv_n
	cov[0][1] *= inv_n
	cov[0][2] *= inv_n
	cov[1][0] = cov[0][1]
	cov[1][1] *= inv_n
	cov[1][2] *= inv_n
	cov[2][0] = cov[0][2]
	cov[2][1] = cov[1][2]
	cov[2][2] *= inv_n
	return mu, cov
}

// apply_color_match_mkl transfers the full 3x3 RGB mean and covariance of ref_img
// onto src via the Monge-Kantorovich Linear optimal transport map, blended by
// strength in [0.0, 1.0]. Regularized for singular/flat images; preserves alpha.
pub fn apply_color_match_mkl(src &core.DecodedPixels, ref_img &core.DecodedPixels, strength f32) !core.DecodedPixels {
	validate_postproc_img(src, 'apply_color_match_mkl(src)')!
	validate_postproc_img(ref_img, 'apply_color_match_mkl(ref)')!
	if !core.is_finite_f32(strength) || strength < 0.0 || strength > 1.0 {
		return error('apply_color_match_mkl: strength=${strength} must be finite in [0.0, 1.0]')
	}
	if strength == 0.0 {
		return core.DecodedPixels{
			pixels:   src.pixels.clone()
			width:    src.width
			height:   src.height
			channels: src.channels
			mime:     src.mime
		}
	}
	mu_s, mut cov_s := rgb_mean_cov(src)
	mu_r, mut cov_r := rgb_mean_cov(ref_img)
	src_trace := cov_s[0][0] + cov_s[1][1] + cov_s[2][2]
	mut t := [3][3]f64{}
	if src_trace >= 1e-8 {
		eps := 1e-5
		cov_s[0][0] += eps
		cov_s[1][1] += eps
		cov_s[2][2] += eps
		cov_r[0][0] += eps
		cov_r[1][1] += eps
		cov_r[2][2] += eps
		s_sqrt := sym3_pow(cov_s, 0.5, eps)
		s_inv_sqrt := sym3_pow(cov_s, -0.5, eps)
		mid := mat3_sym(mat3_mul(mat3_mul(s_sqrt, cov_r), s_sqrt))
		mid_sqrt := sym3_pow(mid, 0.5, eps * eps)
		t = mat3_sym(mat3_mul(mat3_mul(s_inv_sqrt, mid_sqrt), s_inv_sqrt))
	}

	s := f64(strength)
	one_minus_s := 1.0 - s
	n_px := src.width * src.height
	ch := src.channels
	mut out := src.pixels.clone()
	for i := 0; i < n_px; i++ {
		base := i * ch
		sr := f64(src.pixels[base]) / 255.0
		sg := f64(src.pixels[base + 1]) / 255.0
		sb := f64(src.pixels[base + 2]) / 255.0
		dr := sr - mu_s[0]
		dg := sg - mu_s[1]
		db := sb - mu_s[2]
		mr := t[0][0] * dr + t[0][1] * dg + t[0][2] * db + mu_r[0]
		mg := t[1][0] * dr + t[1][1] * dg + t[1][2] * db + mu_r[1]
		mb := t[2][0] * dr + t[2][1] * dg + t[2][2] * db + mu_r[2]
		out[base] = core.clamp_u8_f64((one_minus_s * sr + s * mr) * 255.0)
		out[base + 1] = core.clamp_u8_f64((one_minus_s * sg + s * mg) * 255.0)
		out[base + 2] = core.clamp_u8_f64((one_minus_s * sb + s * mb) * 255.0)
	}
	return core.DecodedPixels{
		pixels:   out
		width:    src.width
		height:   src.height
		channels: ch
		mime:     src.mime
	}
}

// apply_cas_sharpen applies Contrast Adaptive Sharpening (3x3 soft min/max
// adaptive negative lobe) to RGB channels with amount in [0.0, 1.0]. Preserves alpha.
pub fn apply_cas_sharpen(img &core.DecodedPixels, amount f32) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_cas_sharpen')!
	if !core.is_finite_f32(amount) || amount < 0.0 || amount > 1.0 {
		return error('apply_cas_sharpen: amount=${amount} must be finite in [0.0, 1.0]')
	}
	if amount == 0.0 {
		return clone_decoded(img)
	}
	w := img.width
	h := img.height
	ch := img.channels
	peak := -1.0 / (8.0 - 3.0 * f64(amount))
	mut out := img.pixels.clone()
	for y := 0; y < h; y++ {
		ym := if y > 0 { y - 1 } else { 0 }
		yp := if y + 1 < h { y + 1 } else { h - 1 }
		for x := 0; x < w; x++ {
			xm := if x > 0 { x - 1 } else { 0 }
			xp := if x + 1 < w { x + 1 } else { w - 1 }
			dst_base := (y * w + x) * ch
			i_a := (ym * w + xm) * ch
			i_b := (ym * w + x) * ch
			i_c := (ym * w + xp) * ch
			i_d := (y * w + xm) * ch
			i_f := (y * w + xp) * ch
			i_g := (yp * w + xm) * ch
			i_h := (yp * w + x) * ch
			i_i := (yp * w + xp) * ch
			for c := 0; c < 3; c++ {
				a := f64(img.pixels[i_a + c]) / 255.0
				b := f64(img.pixels[i_b + c]) / 255.0
				cc := f64(img.pixels[i_c + c]) / 255.0
				d := f64(img.pixels[i_d + c]) / 255.0
				e := f64(img.pixels[dst_base + c]) / 255.0
				f := f64(img.pixels[i_f + c]) / 255.0
				g := f64(img.pixels[i_g + c]) / 255.0
				hh := f64(img.pixels[i_h + c]) / 255.0
				ii := f64(img.pixels[i_i + c]) / 255.0
				mn1 := math.min(math.min(d, e), math.min(math.min(f, b), hh))
				mn2 := math.min(mn1, math.min(math.min(a, cc), math.min(g, ii)))
				mn := mn1 + mn2
				mx1 := math.max(math.max(d, e), math.max(math.max(f, b), hh))
				mx2 := math.max(mx1, math.max(math.max(a, cc), math.max(g, ii)))
				mx := mx1 + mx2
				mut amp := if mx > 1e-6 {
					math.min(mn, 2.0 - mx) / mx
				} else {
					0.0
				}
				if amp < 0.0 {
					amp = 0.0
				} else if amp > 1.0 {
					amp = 1.0
				}
				wt := math.sqrt(amp) * peak
				denom := 1.0 + 4.0 * wt
				v := if math.abs(denom) > 1e-6 {
					((b + d + f + hh) * wt + e) / denom
				} else {
					e
				}
				out[dst_base + c] = core.clamp_u8_f64(v * 255.0)
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: ch
		mime:     img.mime
	}
}

@[inline]
fn splitmix64_mix(state u64) u64 {
	mut z := state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

@[inline]
fn rand_signed_unit(state u64) (f64, u64) {
	// Sum of two uniform [-0.5, 0.5] samples gives a zero-mean triangular distribution in [-1, 1].
	s1 := state + 0x9e3779b97f4a7c15
	s2 := s1 + 0x9e3779b97f4a7c15
	u1 := f64(splitmix64_mix(s1) >> 11) * (1.0 / 9007199254740992.0) - 0.5
	u2 := f64(splitmix64_mix(s2) >> 11) * (1.0 / 9007199254740992.0) - 0.5
	return u1 + u2, s2
}

// apply_film_grain adds deterministic seeded luma/chroma film grain weighted
// toward midtones to RGB channels while preserving alpha.
pub fn apply_film_grain(img &core.DecodedPixels, intensity f32, saturation_mix f32, seed u64) !core.DecodedPixels {
	validate_postproc_img(img, 'apply_film_grain')!
	if !core.is_finite_f32(intensity) || intensity < 0.0 || intensity > 1.0 {
		return error('apply_film_grain: intensity=${intensity} must be finite in [0.0, 1.0]')
	}
	if !core.is_finite_f32(saturation_mix) || saturation_mix < 0.0 || saturation_mix > 1.0 {
		return error('apply_film_grain: saturation_mix=${saturation_mix} must be finite in [0.0, 1.0]')
	}
	if intensity == 0.0 {
		return core.DecodedPixels{
			pixels:   img.pixels.clone()
			width:    img.width
			height:   img.height
			channels: img.channels
			mime:     img.mime
		}
	}
	n_px := img.width * img.height
	ch := img.channels
	amt := f64(intensity)
	sat := f64(saturation_mix)
	one_minus_sat := 1.0 - sat
	mut rng := seed ^ 0x517cc1b727220a95
	mut out := img.pixels.clone()
	for i := 0; i < n_px; i++ {
		base := i * ch
		r := f64(img.pixels[base]) / 255.0
		g := f64(img.pixels[base + 1]) / 255.0
		b := f64(img.pixels[base + 2]) / 255.0
		luma := 0.2126 * r + 0.7152 * g + 0.0722 * b
		env := 0.35 + 0.65 * 4.0 * luma * (1.0 - luma)
		n_luma, rng1 := rand_signed_unit(rng)
		n_r, rng2 := rand_signed_unit(rng1)
		n_g, rng3 := rand_signed_unit(rng2)
		n_b, rng4 := rand_signed_unit(rng3)
		rng = rng4
		gr := (one_minus_sat * n_luma + sat * n_r) * amt * env
		gg := (one_minus_sat * n_luma + sat * n_g) * amt * env
		gb := (one_minus_sat * n_luma + sat * n_b) * amt * env
		out[base] = core.clamp_u8_f64((r + gr) * 255.0)
		out[base + 1] = core.clamp_u8_f64((g + gg) * 255.0)
		out[base + 2] = core.clamp_u8_f64((b + gb) * 255.0)
	}
	return core.DecodedPixels{
		pixels:   out
		width:    img.width
		height:   img.height
		channels: ch
		mime:     img.mime
	}
}

// sample_rgba_premul_bilinear samples src at floating-point pixel coordinates (px, py)
// by weighting the 4 bilinear taps by their source alpha and un-premultiplying RGB by
// the total alpha weight, preventing dark fringes along transparent edges.
pub fn sample_rgba_premul_bilinear(src []u8, w int, h int, px_in f64, py_in f64) [4]u8 {
	if w <= 0 || h <= 0 || src.len < w * h * 4 {
		return [4]u8{}
	}
	if math.is_nan(px_in) || math.is_nan(py_in) || math.is_inf(px_in, 0) || math.is_inf(py_in, 0) {
		return [4]u8{}
	}
	if px_in < -0.5 || py_in < -0.5 || px_in > f64(w) - 0.5 || py_in > f64(h) - 0.5 {
		return [4]u8{}
	}
	px := core.clamp_f64(px_in, 0.0, f64(w - 1))
	py := core.clamp_f64(py_in, 0.0, f64(h - 1))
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
	return [core.clamp_u8_f64(r), core.clamp_u8_f64(g), core.clamp_u8_f64(b), core.clamp_u8_f64(a)]!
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

// resize_pixels_for_edit_mode resizes src to target_w x target_h according to EditResizeMode.
// In .pad mode: 4-channel RGBA images pad with pad_rgba; 3-channel RGB images replicate nearest
// clamped border pixels when edge_pad_rgb is true, or fill with pad_rgba[0..3] otherwise.
pub fn resize_pixels_for_edit_mode(src &core.DecodedPixels, target_w int, target_h int, mode core.EditResizeMode, pad_rgba [4]u8, edge_pad_rgb bool) !core.DecodedPixels {
	validate_postproc_img(src, 'resize_pixels_for_edit_mode')!
	if target_w <= 0 || target_h <= 0 || target_w > max_postproc_dim
		|| target_h > max_postproc_dim {
		return error('resize_pixels_for_edit_mode: invalid target dims ${target_w}x${target_h}')
	}
	dst_hw := i64(target_w) * i64(target_h)
	dst_bytes := dst_hw * i64(src.channels)
	if src.width == target_w && src.height == target_h {
		return core.DecodedPixels{
			pixels:   src.pixels.clone()
			width:    src.width
			height:   src.height
			channels: src.channels
			mime:     src.mime
		}
	}
	match mode {
		.stretch {
			return resize_lanczos3(src, target_w, target_h)
		}
		.crop {
			box := aspect_cover_crop_box(src.width, src.height, target_w, target_h)
			cropped := crop_pixels_checked(src, box)!
			return resize_lanczos3(&cropped, target_w, target_h)
		}
		.pad {
			fit := aspect_contain_fit_rect(src.width, src.height, target_w, target_h)
			scaled := resize_lanczos3(src, fit.w, fit.h)!
			ch := scaled.channels
			mut out := []u8{len: int(dst_bytes)}
			if ch == 4 {
				if pad_rgba[0] != 0 || pad_rgba[1] != 0 || pad_rgba[2] != 0 || pad_rgba[3] != 0 {
					for i := 0; i < int(dst_hw); i++ {
						off := i * 4
						out[off] = pad_rgba[0]
						out[off + 1] = pad_rgba[1]
						out[off + 2] = pad_rgba[2]
						out[off + 3] = pad_rgba[3]
					}
				}
			} else if edge_pad_rgb {
				for y := 0; y < target_h; y++ {
					sy := core.clamp_i(y - fit.y, 0, fit.h - 1)
					for x := 0; x < target_w; x++ {
						if x >= fit.x && x < fit.x + fit.w && y >= fit.y && y < fit.y + fit.h {
							continue
						}
						sx := core.clamp_i(x - fit.x, 0, fit.w - 1)
						src_off := (sy * fit.w + sx) * ch
						dst_off := (y * target_w + x) * ch
						for c := 0; c < ch; c++ {
							out[dst_off + c] = scaled.pixels[src_off + c]
						}
					}
				}
			} else {
				mut any_nonzero := false
				for c := 0; c < ch; c++ {
					if pad_rgba[c] != 0 {
						any_nonzero = true
						break
					}
				}
				if any_nonzero {
					for i := 0; i < int(dst_hw); i++ {
						off := i * ch
						for c := 0; c < ch; c++ {
							out[off + c] = pad_rgba[c]
						}
					}
				}
			}
			row_bytes := fit.w * ch
			for dy := 0; dy < fit.h; dy++ {
				src_off := dy * row_bytes
				dst_off := ((fit.y + dy) * target_w + fit.x) * ch
				unsafe {
					vmemcpy(&out[dst_off], &scaled.pixels[src_off], row_bytes)
				}
			}
			return core.DecodedPixels{
				pixels:   out
				width:    target_w
				height:   target_h
				channels: ch
				mime:     src.mime
			}
		}
	}
}
