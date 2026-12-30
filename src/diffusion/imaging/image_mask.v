module imaging

import math
import diffusion.core

pub fn mask_clamp_int(v int, lo int, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

pub fn mask_clamp_u8_f32(v f32) u8 {
	if math.is_nan(f64(v)) || v <= 0.0 {
		return 0
	}
	if v >= 255.0 {
		return 255
	}
	return u8(math.round(f64(v)))
}

pub fn mask_validate_decoded(img &core.DecodedPixels, label string) ! {
	if img.width <= 0 || img.height <= 0 {
		return error('${label} has invalid dimensions ${img.width}x${img.height}')
	}
	if img.channels != 3 && img.channels != 4 {
		return error('${label} has unsupported channel count ${img.channels} (expected 3 or 4)')
	}
	expected := i64(img.width) * i64(img.height) * i64(img.channels)
	if i64(img.pixels.len) != expected {
		return error('${label} buffer length mismatch: got ${img.pixels.len}, expected ${expected}')
	}
}

pub fn mask_extract_gray(mask &core.DecodedPixels) []u8 {
	n := mask.width * mask.height
	ch := mask.channels
	mut gray := []u8{len: n}
	for i := 0; i < n; i++ {
		gray[i] = mask_clamp_u8_f32(core.mask_pixel_luma_f32(mask.pixels, i * ch, ch) * f32(255.0))
	}
	return gray
}

fn mask_expand_gray_to_rgb(gray []u8, width int, height int) core.DecodedPixels {
	mut px := []u8{len: width * height * 3}
	for i, v in gray {
		off := i * 3
		px[off] = v
		px[off + 1] = v
		px[off + 2] = v
	}
	return core.DecodedPixels{
		pixels:   px
		width:    width
		height:   height
		channels: 3
		mime:     'image/png'
	}
}

// Separable sliding-window morphological max (dilate=true) or min (dilate=false)
// using a monotonic deque for O(W*H) time regardless of radius.
fn mask_morph_1d(src []u8, dst_len int, radius int, dilate bool, step int, count int, base int, mut dst []u8) {
	_ = dst_len
	mut dq_idx := []int{cap: count}
	mut head := 0
	mut cur_push := -1
	for i := 0; i < count; i++ {
		win_lo := if i - radius < 0 { 0 } else { i - radius }
		win_hi := if i + radius >= count { count - 1 } else { i + radius }
		for cur_push < win_hi {
			cur_push++
			val := src[base + cur_push * step]
			for dq_idx.len > head {
				tail_val := src[base + dq_idx[dq_idx.len - 1] * step]
				pop := if dilate { val >= tail_val } else { val <= tail_val }
				if !pop {
					break
				}
				dq_idx.pop()
			}
			dq_idx << cur_push
		}
		for head < dq_idx.len && dq_idx[head] < win_lo {
			head++
		}
		dst[base + i * step] = src[base + dq_idx[head] * step]
	}
}

pub fn mask_morph_separable(gray []u8, w int, h int, radius int, dilate bool) []u8 {
	if radius <= 0 {
		return gray.clone()
	}
	mut tmp := []u8{len: w * h}
	for y := 0; y < h; y++ {
		mask_morph_1d(gray, w * h, radius, dilate, 1, w, y * w, mut tmp)
	}
	mut out := []u8{len: w * h}
	for x := 0; x < w; x++ {
		mask_morph_1d(tmp, w * h, radius, dilate, w, h, x, mut out)
	}
	return out
}

// Separable sliding-window box blur pass writing into caller-provided dst/tmp buffers.
fn mask_box_blur_pass_gray_into(src []u8, w int, h int, radius int, mut tmp []u8, mut dst []u8) {
	if radius <= 0 {
		unsafe {
			vmemcpy(dst.data, src.data, w * h)
		}
		return
	}
	win := 2 * radius + 1
	for y := 0; y < h; y++ {
		row := y * w
		mut sum := int(0)
		for k := -radius; k <= radius; k++ {
			sx := mask_clamp_int(k, 0, w - 1)
			sum += int(src[row + sx])
		}
		for x := 0; x < w; x++ {
			tmp[row + x] = u8((sum + win / 2) / win)
			sub_x := mask_clamp_int(x - radius, 0, w - 1)
			add_x := mask_clamp_int(x + radius + 1, 0, w - 1)
			sum += int(src[row + add_x]) - int(src[row + sub_x])
		}
	}
	tile_x := 64
	for xb := 0; xb < w; xb += tile_x {
		x_end := if xb + tile_x < w { xb + tile_x } else { w }
		for x := xb; x < x_end; x++ {
			mut sum := int(0)
			for k := -radius; k <= radius; k++ {
				sy := mask_clamp_int(k, 0, h - 1)
				sum += int(tmp[sy * w + x])
			}
			for y := 0; y < h; y++ {
				dst[y * w + x] = u8((sum + win / 2) / win)
				sub_y := mask_clamp_int(y - radius, 0, h - 1)
				add_y := mask_clamp_int(y + radius + 1, 0, h - 1)
				sum += int(tmp[add_y * w + x]) - int(tmp[sub_y * w + x])
			}
		}
	}
}

pub fn mask_box_blur_3pass_rgb(pixels []u8, w int, h int, ch int, radius int) []u8 {
	if radius <= 0 {
		return pixels.clone()
	}
	mut cur := pixels.clone()
	win := 2 * radius + 1
	mut tmp := []u8{len: cur.len}
	tile_x := 32
	for _ in 0 .. 3 {
		// Horizontal pass
		for y := 0; y < h; y++ {
			row := y * w
			for c := 0; c < ch; c++ {
				mut sum := int(0)
				for k := -radius; k <= radius; k++ {
					sx := mask_clamp_int(k, 0, w - 1)
					sum += int(cur[(row + sx) * ch + c])
				}
				for x := 0; x < w; x++ {
					tmp[(row + x) * ch + c] = u8((sum + win / 2) / win)
					sub_x := mask_clamp_int(x - radius, 0, w - 1)
					add_x := mask_clamp_int(x + radius + 1, 0, w - 1)
					sum += int(cur[(row + add_x) * ch + c]) - int(cur[(row + sub_x) * ch + c])
				}
			}
		}
		// Cache-blocked vertical pass
		for xb := 0; xb < w; xb += tile_x {
			x_end := if xb + tile_x < w { xb + tile_x } else { w }
			for x := xb; x < x_end; x++ {
				for c := 0; c < ch; c++ {
					mut sum := int(0)
					for k := -radius; k <= radius; k++ {
						sy := mask_clamp_int(k, 0, h - 1)
						sum += int(tmp[(sy * w + x) * ch + c])
					}
					for y := 0; y < h; y++ {
						cur[(y * w + x) * ch + c] = u8((sum + win / 2) / win)
						sub_y := mask_clamp_int(y - radius, 0, h - 1)
						add_y := mask_clamp_int(y + radius + 1, 0, h - 1)
						sum += int(tmp[(add_y * w + x) * ch + c]) - int(tmp[(sub_y * w + x) * ch + c])
					}
				}
			}
		}
	}
	return cur
}

// process_inpaint_mask applies clamped morphological expand/contract, 3-pass
// separable box-blur feathering, and optional inversion to an inpaint mask.
pub fn process_inpaint_mask(mask &core.DecodedPixels, expand_px int, feather_px int, invert bool) !core.DecodedPixels {
	mask_validate_decoded(mask, 'inpaint mask')!
	exp := mask_clamp_int(expand_px, -64, 64)
	fea := mask_clamp_int(feather_px, 0, 64)
	mut gray := mask_extract_gray(mask)
	if exp > 0 {
		gray = mask_morph_separable(gray, mask.width, mask.height, exp, true)
	} else if exp < 0 {
		gray = mask_morph_separable(gray, mask.width, mask.height, -exp, false)
	}
	if fea > 0 {
		r := (fea + 1) / 2
		mut tmp := []u8{len: gray.len}
		mut scratch := []u8{len: gray.len}
		mask_box_blur_pass_gray_into(gray, mask.width, mask.height, r, mut tmp, mut scratch)
		mask_box_blur_pass_gray_into(scratch, mask.width, mask.height, r, mut tmp, mut gray)
		mask_box_blur_pass_gray_into(gray, mask.width, mask.height, r, mut tmp, mut scratch)
		unsafe {
			vmemcpy(gray.data, scratch.data, gray.len)
		}
	}
	if invert {
		for i := 0; i < gray.len; i++ {
			gray[i] = u8(255 - int(gray[i]))
		}
	}
	return mask_expand_gray_to_rgb(gray, mask.width, mask.height)
}

fn align_crop_span(lo int, hi int, limit int, stride int) (int, int) {
	if stride <= 1 || limit < stride {
		return lo, hi - lo + 1
	}
	mut x1 := (lo / stride) * stride
	mut span := hi - x1 + 1
	rem := span % stride
	if rem != 0 {
		span += stride - rem
	}
	if span > limit {
		if hi >= (limit / stride) * stride {
			return 0, limit
		}
		span = (limit / stride) * stride
		x1 = 0
	} else if x1 + span > limit {
		x1 = ((limit - span) / stride) * stride
		if x1 < 0 {
			x1 = 0
		}
		if x1 + span <= hi {
			span = limit - x1
		}
	}
	return x1, span
}

// compute_inpaint_crop_box_aligned returns the mask foreground bounding box expanded by
// clamped padding_px and aligned outward to stride (w % stride == 0 && h % stride == 0
// whenever img_w/img_h allow covering foreground within bounds). When img_w/img_h is not
// divisible by stride and foreground touches the trailing strip past (limit/stride)*stride,
// the right/bottom edge extends to limit so foreground pixels are never dropped.
pub fn compute_inpaint_crop_box_aligned(mask &core.DecodedPixels, padding_px int, img_w int, img_h int, stride int) !core.InpaintCropBox {
	mask_validate_decoded(mask, 'inpaint mask')!
	if img_w <= 0 || img_h <= 0 {
		return error('compute_inpaint_crop_box: invalid image dims ${img_w}x${img_h}')
	}
	if stride <= 0 {
		return error('compute_inpaint_crop_box_aligned: stride must be > 0, got ${stride}')
	}
	if mask.width != img_w || mask.height != img_h {
		return error('compute_inpaint_crop_box: mask dims ${mask.width}x${mask.height} != image dims ${img_w}x${img_h}')
	}
	pad := mask_clamp_int(padding_px, 0, 256)
	gray := mask_extract_gray(mask)
	mut min_x := img_w
	mut min_y := img_h
	mut max_x := -1
	mut max_y := -1
	for y := 0; y < img_h; y++ {
		row := y * img_w
		for x := 0; x < img_w; x++ {
			if gray[row + x] > 0 {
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
	if max_x < min_x || max_y < min_y {
		fx, fw := align_crop_span(0, img_w - 1, img_w, stride)
		fy, fh := align_crop_span(0, img_h - 1, img_h, stride)
		return core.InpaintCropBox{
			x: fx
			y: fy
			w: fw
			h: fh
		}
	}
	raw_x1 := mask_clamp_int(min_x - pad, 0, img_w - 1)
	raw_y1 := mask_clamp_int(min_y - pad, 0, img_h - 1)
	raw_x2 := mask_clamp_int(max_x + pad, raw_x1, img_w - 1)
	raw_y2 := mask_clamp_int(max_y + pad, raw_y1, img_h - 1)
	ax, aw := align_crop_span(raw_x1, raw_x2, img_w, stride)
	ay, ah := align_crop_span(raw_y1, raw_y2, img_h, stride)
	return core.InpaintCropBox{
		x: ax
		y: ay
		w: aw
		h: ah
	}
}

// crop_pixels extracts box from img with strict bounds verification.
pub fn crop_pixels(img &core.DecodedPixels, box core.InpaintCropBox) !core.DecodedPixels {
	mask_validate_decoded(img, 'crop_pixels source')!
	if box.x < 0 || box.y < 0 || box.w <= 0 || box.h <= 0 || box.x + box.w > img.width
		|| box.y + box.h > img.height {
		return error('crop_pixels: box (${box.x},${box.y} ${box.w}x${box.h}) out of bounds for ${img.width}x${img.height}')
	}
	ch := img.channels
	row_bytes := box.w * ch
	mut out := []u8{len: box.h * row_bytes}
	for dy := 0; dy < box.h; dy++ {
		src_off := ((box.y + dy) * img.width + box.x) * ch
		dst_off := dy * row_bytes
		unsafe {
			vmemcpy(&out[dst_off], &img.pixels[src_off], row_bytes)
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    box.w
		height:   box.h
		channels: ch
		mime:     img.mime
	}
}

pub fn mask_resize_bilinear(img &core.DecodedPixels, target_w int, target_h int) core.DecodedPixels {
	if img.width == target_w && img.height == target_h {
		return core.DecodedPixels{
			pixels:   img.pixels.clone()
			width:    img.width
			height:   img.height
			channels: img.channels
			mime:     img.mime
		}
	}
	ch := img.channels
	if ch == 4 {
		if premul_px := resize_rgba_premul_bilinear(img.pixels, img.width, img.height, target_w, target_h) {
			return core.DecodedPixels{
				pixels:   premul_px
				width:    target_w
				height:   target_h
				channels: ch
				mime:     img.mime
			}
		}
	}
	mut out := []u8{len: target_w * target_h * ch}
	sx := f32(img.width) / f32(target_w)
	sy := f32(img.height) / f32(target_h)
	for y := 0; y < target_h; y++ {
		fy := (f32(y) + f32(0.5)) * sy - f32(0.5)
		y0 := mask_clamp_int(int(math.floor(f64(fy))), 0, img.height - 1)
		y1 := mask_clamp_int(y0 + 1, 0, img.height - 1)
		wy := if fy < 0.0 {
			f32(0.0)
		} else if fy > f32(img.height - 1) {
			f32(0.0)
		} else {
			fy - f32(y0)
		}
		for x := 0; x < target_w; x++ {
			fx := (f32(x) + f32(0.5)) * sx - f32(0.5)
			x0 := mask_clamp_int(int(math.floor(f64(fx))), 0, img.width - 1)
			x1 := mask_clamp_int(x0 + 1, 0, img.width - 1)
			wx := if fx < 0.0 {
				f32(0.0)
			} else if fx > f32(img.width - 1) {
				f32(0.0)
			} else {
				fx - f32(x0)
			}
			dst_off := (y * target_w + x) * ch
			for c := 0; c < ch; c++ {
				v00 := f32(img.pixels[(y0 * img.width + x0) * ch + c])
				v10 := f32(img.pixels[(y0 * img.width + x1) * ch + c])
				v01 := f32(img.pixels[(y1 * img.width + x0) * ch + c])
				v11 := f32(img.pixels[(y1 * img.width + x1) * ch + c])
				top := v00 * (f32(1.0) - wx) + v10 * wx
				bot := v01 * (f32(1.0) - wx) + v11 * wx
				out[dst_off + c] = mask_clamp_u8_f32(top * (f32(1.0) - wy) + bot * wy)
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    target_w
		height:   target_h
		channels: ch
		mime:     img.mime
	}
}

// mask_resize_with_mode resizes a mask buffer to target_w x target_h according to EditResizeMode,
// using zero-initialized margins in .pad mode to stay aligned with init images and control maps.
pub fn mask_resize_with_mode(img &core.DecodedPixels, target_w int, target_h int, mode core.EditResizeMode) core.DecodedPixels {
	if img.width == target_w && img.height == target_h {
		return mask_resize_bilinear(img, target_w, target_h)
	}
	match mode {
		.stretch {
			return mask_resize_bilinear(img, target_w, target_h)
		}
		.crop {
			box := aspect_cover_crop_box(img.width, img.height, target_w, target_h)
			cropped := crop_pixels_checked(img, box) or {
				panic('mask_resize_with_mode: crop_pixels_checked failed unexpectedly: ${err}')
			}
			return mask_resize_bilinear(&cropped, target_w, target_h)
		}
		.pad {
			fit := aspect_contain_fit_rect(img.width, img.height, target_w, target_h)
			scaled := mask_resize_bilinear(img, fit.w, fit.h)
			ch := scaled.channels
			row_bytes := fit.w * ch
			mut out := []u8{len: target_w * target_h * ch}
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
				mime:     img.mime
			}
		}
	}
}

// binarize_mask_for_paste converts any non-zero mask pixel to 255 while keeping
// zero pixels at 0 so pasting an already-feathered inpaint patch preserves its
// single-pass alpha blend instead of applying alpha^2 double-feathering.
pub fn binarize_mask_for_paste(mask &core.DecodedPixels) core.DecodedPixels {
	gray := mask_extract_gray(mask)
	mut out := []u8{len: gray.len * 3}
	for i, v in gray {
		b := if v > 0 { u8(255) } else { u8(0) }
		off := i * 3
		out[off] = b
		out[off + 1] = b
		out[off + 2] = b
	}
	return core.DecodedPixels{
		pixels:   out
		width:    mask.width
		height:   mask.height
		channels: 3
		mime:     mask.mime
	}
}

// paste_feathered_crop composites patch back into base inside box using mask alpha.
// Unmasked pixels outside box remain bit-exact identical to base.
pub fn paste_feathered_crop(base &core.DecodedPixels, patch &core.DecodedPixels, mask &core.DecodedPixels, box core.InpaintCropBox) !core.DecodedPixels {
	mask_validate_decoded(base, 'paste_feathered_crop base')!
	mask_validate_decoded(patch, 'paste_feathered_crop patch')!
	mask_validate_decoded(mask, 'paste_feathered_crop mask')!
	if mask.width != base.width || mask.height != base.height {
		return error('paste_feathered_crop: mask dims ${mask.width}x${mask.height} != base dims ${base.width}x${base.height}')
	}
	if box.x < 0 || box.y < 0 || box.w <= 0 || box.h <= 0 || box.x + box.w > base.width
		|| box.y + box.h > base.height {
		return error('paste_feathered_crop: box (${box.x},${box.y} ${box.w}x${box.h}) out of bounds for ${base.width}x${base.height}')
	}
	fit_patch := mask_resize_bilinear(patch, box.w, box.h)
	gray := mask_extract_gray(mask)
	ch := base.channels
	pch := fit_patch.channels
	mut out := base.pixels.clone()
	for dy := 0; dy < box.h; dy++ {
		by := box.y + dy
		for dx := 0; dx < box.w; dx++ {
			bx := box.x + dx
			alpha := f32(gray[by * base.width + bx]) / f32(255.0)
			if alpha <= 0.0 {
				continue
			}
			inv_a := f32(1.0) - alpha
			b_off := (by * base.width + bx) * ch
			p_off := (dy * box.w + dx) * pch
			for c := 0; c < ch; c++ {
				if c == 3 && pch < 4 {
					// Preserve base alpha when pasting an opaque RGB patch onto an RGBA base.
					continue
				}
				pv := if c < pch { f32(fit_patch.pixels[p_off + c]) } else { f32(255.0) }
				out[b_off + c] = mask_clamp_u8_f32(f32(base.pixels[b_off + c]) * inv_a + pv * alpha)
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    base.width
		height:   base.height
		channels: ch
		mime:     base.mime
	}
}

// prepare_wired_edit_args applies single-stage strength and mask feathering for
// wired GPU backends (and direct backend.generate_fn callers).
pub fn prepare_wired_edit_args(plan &core.WorkflowPlan, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, strength f32, mask_feather int) !(core.WorkflowPlan, ?core.DecodedPixels) {
	mut eff_plan := *plan
	if init_image != none {
		if !core.is_finite_f32(strength) || strength <= 0.0 || strength > 1.0 {
			return error('prepare_wired_edit_args: strength must be finite in (0.0, 1.0], got ${strength}')
		}
	}
	if init_image != none && plan.stages.len == 1 {
		mut changed := false
		mut stages := []core.WorkflowStage{cap: plan.stages.len}
		for st in plan.stages {
			// Compare against f32(1e-6) widened to f64 (exact truth-table parity with
			// decimal 1e-6 for all f32 pairs since f32 has no value between
			// 9.999999974752427e-7 and 1.0000001111620804e-6) so the boundary is reachable.
			if math.abs(f64(st.denoise - strength)) > f64(f32(1e-6)) {
				changed = true
				stages << core.WorkflowStage{
					...st
					denoise: strength
				}
			} else {
				stages << st
			}
		}
		if changed {
			eff_plan = core.WorkflowPlan{
				...(*plan)
				stages: stages
			}
		}
	}
	mut eff_mask := mask
	if mask_feather > 0 {
		if m := mask {
			eff_mask = process_inpaint_mask(&m, 0, mask_feather, false)!
		}
	}
	return eff_plan, eff_mask
}

const soft_blend_lut_steps = 256
const soft_blend_lut_size = soft_blend_lut_steps + 1

@[inline]
fn eval_soft_blend_scalar(x f64, bias f64, use_sigmoid bool, k f64, center f64, s0 f64, span f64) f64 {
	r := math.pow(x, bias)
	if !use_sigmoid || span <= 1e-12 {
		return r
	}
	sv := 1.0 / (1.0 + math.exp(-k * (r - center)))
	normed := (sv - s0) / span
	return math.max(0.0, math.min(1.0, normed))
}

// compute_soft_blend_mask shapes a normalized [0, 1] inpaint mask across denoising
// progress step_frac using a precomputed 256-interval (257-knot) LUT for the
// power-curve transition ramp and normalized contrast sigmoid. Uses u=sqrt(x)
// knot clustering for schedule_bias < 1.0, mirrored u=1-sqrt(1-x) clustering
// for schedule_bias > 1.0, direct scalar fallback on sub-knot values below
// 9/65536 (idx < 3) when schedule_bias < 0.5, and direct scalar evaluation for
// small masks (< 256 elements) or extreme steep configs (bias < 0.2, bias > 8.0, or
// transition_contrast > 16.0). When cfg.enabled == false, returns base_mask
// bit-exact. Interior 1.0 and exterior 0.0 values are preserved exactly.
pub fn compute_soft_blend_mask(base_mask []f32, step_frac f32, cfg core.SoftBlendConfig) ![]f32 {
	if base_mask.len == 0 {
		return error('compute_soft_blend_mask: base_mask must be non-empty')
	}
	if !core.is_finite_f32(step_frac) || step_frac < 0.0 || step_frac > 1.0 {
		return error('compute_soft_blend_mask: step_frac must be finite in [0.0, 1.0], got ${step_frac}')
	}
	for i, v in base_mask {
		if !core.is_finite_f32(v) || v < f32(0.0) || v > f32(1.0) {
			return error('compute_soft_blend_mask: base_mask[${i}] must be finite in [0.0, 1.0], got ${v}')
		}
	}
	if !cfg.enabled {
		return base_mask.clone()
	}
	core.validate_soft_blend_cfg(cfg)!
	bias := f64(cfg.schedule_bias)
	k := f64(cfg.transition_contrast)
	center := math.max(0.1, math.min(0.9, 0.5 + 0.35 * f64(cfg.preservation_strength) * f64(step_frac)))
	use_sigmoid := k > 0.0
	s0 := if use_sigmoid { 1.0 / (1.0 + math.exp(k * center)) } else { 0.0 }
	s1 := if use_sigmoid { 1.0 / (1.0 + math.exp(-k * (1.0 - center))) } else { 1.0 }
	span := s1 - s0
	mut out := []f32{len: base_mask.len}
	use_lut := base_mask.len >= soft_blend_lut_steps && bias >= 0.2 && bias <= 8.0 && k <= 16.0
	if !use_lut {
		for i, raw in base_mask {
			if raw <= 0.0 {
				out[i] = 0.0
				continue
			}
			if raw >= 1.0 {
				out[i] = 1.0
				continue
			}
			out[i] = f32(eval_soft_blend_scalar(f64(raw), bias, use_sigmoid, k, center,
				s0, span))
		}
		return out
	}
	use_sqrt_lo := bias < 1.0
	use_sqrt_hi := bias > 1.0
	mut lut := [soft_blend_lut_size]f64{}
	lut[0] = 0.0
	lut[soft_blend_lut_steps] = 1.0
	inv_steps := 1.0 / f64(soft_blend_lut_steps)
	for j := 1; j < soft_blend_lut_steps; j++ {
		u_j := f64(j) * inv_steps
		x_j := if use_sqrt_lo {
			u_j * u_j
		} else if use_sqrt_hi {
			t := 1.0 - u_j
			1.0 - t * t
		} else {
			u_j
		}
		lut[j] = eval_soft_blend_scalar(x_j, bias, use_sigmoid, k, center, s0, span)
	}
	steps_f := f64(soft_blend_lut_steps)
	steep_sub_knot := bias < 0.5
	for i, raw in base_mask {
		if raw <= 0.0 {
			out[i] = 0.0
			continue
		}
		if raw >= 1.0 {
			out[i] = 1.0
			continue
		}
		x := f64(raw)
		u := if use_sqrt_lo {
			math.sqrt(x)
		} else if use_sqrt_hi {
			1.0 - math.sqrt(1.0 - x)
		} else {
			x
		}
		scaled := u * steps_f
		idx := int(scaled)
		if idx < 3 && steep_sub_knot {
			out[i] = f32(eval_soft_blend_scalar(x, bias, use_sigmoid, k, center, s0, span))
			continue
		}
		if idx >= soft_blend_lut_steps {
			out[i] = 1.0
			continue
		}
		frac := scaled - f64(idx)
		out[i] = f32(lut[idx] + frac * (lut[idx + 1] - lut[idx]))
	}
	return out
}

// blend_decoded_inpaint_mask composites generated pixels over src using m,
// applying compute_soft_blend_mask when soft_blend.enabled is true.
pub fn blend_decoded_inpaint_mask(mut pixels []u8, src &core.DecodedPixels, m &core.DecodedPixels, out_ch int, soft_blend core.SoftBlendConfig) ! {
	final_w := src.width
	final_h := src.height
	if m.width != final_w || m.height != final_h || pixels.len != final_w * final_h * out_ch {
		return error('blend_decoded_inpaint_mask: dim/len mismatch mask=${m.width}x${m.height} src=${final_w}x${final_h} pixels=${pixels.len} expected=${final_w * final_h * out_ch}')
	}
	mut mask_vals := []f32{len: final_w * final_h}
	for py := 0; py < final_h; py++ {
		for px := 0; px < final_w; px++ {
			mi := (py * m.width + px) * m.channels
			v := core.mask_pixel_luma_f32(m.pixels, mi, m.channels)
			mask_vals[py * final_w + px] = if v < 0.0 {
				f32(0.0)
			} else if v > 1.0 {
				f32(1.0)
			} else {
				v
			}
		}
	}
	eff_vals := if soft_blend.enabled {
		compute_soft_blend_mask(mask_vals, f32(1.0), soft_blend)!
	} else {
		mask_vals
	}
	for py := 0; py < final_h; py++ {
		for px := 0; px < final_w; px++ {
			alpha := eff_vals[py * final_w + px]
			for c := 0; c < out_ch; c++ {
				pi := (py * final_w + px) * out_ch + c
				sv := if c < src.channels {
					f32(src.pixels[(py * src.width + px) * src.channels + c])
				} else if c == 3 {
					f32(255.0)
				} else {
					f32(src.pixels[(py * src.width + px) * src.channels])
				}
				pixels[pi] = mask_clamp_u8_f32(sv * (f32(1.0) - alpha) + f32(pixels[pi]) * alpha)
			}
		}
	}
}

fn sample_bilinear_pixel(img &core.DecodedPixels, fx f64, fy f64, ch int) u8 {
	if math.is_nan(fx) || math.is_nan(fy) || math.is_inf(fx, 0) || math.is_inf(fy, 0) {
		return 0
	}
	clamped_x := math.max(0.0, math.min(f64(img.width - 1), fx))
	clamped_y := math.max(0.0, math.min(f64(img.height - 1), fy))
	x0 := int(math.floor(clamped_x))
	y0 := int(math.floor(clamped_y))
	x1 := if x0 + 1 < img.width { x0 + 1 } else { x0 }
	y1 := if y0 + 1 < img.height { y0 + 1 } else { y0 }
	wx := clamped_x - f64(x0)
	wy := clamped_y - f64(y0)
	c := img.channels
	v00 := f64(img.pixels[(y0 * img.width + x0) * c + ch])
	v01 := f64(img.pixels[(y0 * img.width + x1) * c + ch])
	v10 := f64(img.pixels[(y1 * img.width + x0) * c + ch])
	v11 := f64(img.pixels[(y1 * img.width + x1) * c + ch])
	top := v00 * (1.0 - wx) + v01 * wx
	bot := v10 * (1.0 - wx) + v11 * wx
	return u8(math.max(0.0, math.min(255.0, math.round(top * (1.0 - wy) + bot * wy))))
}

// resize_pixels_with_mode resizes a ControlNet input image to dst_w x dst_h
// using crop (cover + center crop), fill (contain + letterbox), or just_resize.
pub fn resize_pixels_with_mode(img &core.DecodedPixels, dst_w int, dst_h int, mode core.ControlResizeMode) core.DecodedPixels {
	if dst_w <= 0 || dst_h <= 0 || img.width <= 0 || img.height <= 0 || img.channels <= 0 {
		return core.DecodedPixels{
			pixels:   img.pixels.clone()
			width:    img.width
			height:   img.height
			channels: img.channels
			mime:     img.mime
		}
	}
	if img.width == dst_w && img.height == dst_h {
		return core.DecodedPixels{
			pixels:   img.pixels.clone()
			width:    img.width
			height:   img.height
			channels: img.channels
			mime:     img.mime
		}
	}
	ch := img.channels
	mut out := []u8{len: dst_w * dst_h * ch}
	if mode == .just_resize {
		sx_scale := if dst_w > 1 { f64(img.width - 1) / f64(dst_w - 1) } else { 0.0 }
		sy_scale := if dst_h > 1 { f64(img.height - 1) / f64(dst_h - 1) } else { 0.0 }
		for y := 0; y < dst_h; y++ {
			fy := f64(y) * sy_scale
			for x := 0; x < dst_w; x++ {
				fx := f64(x) * sx_scale
				dst_base := (y * dst_w + x) * ch
				for c := 0; c < ch; c++ {
					out[dst_base + c] = sample_bilinear_pixel(img, fx, fy, c)
				}
			}
		}
		return core.DecodedPixels{
			pixels:   out
			width:    dst_w
			height:   dst_h
			channels: ch
			mime:     img.mime
		}
	}
	src_aspect := f64(img.width) / f64(img.height)
	dst_aspect := f64(dst_w) / f64(dst_h)
	if mode == .crop {
		mut crop_w := f64(img.width)
		mut crop_h := f64(img.height)
		if src_aspect > dst_aspect {
			crop_w = f64(img.height) * dst_aspect
		} else {
			crop_h = f64(img.width) / dst_aspect
		}
		ox := (f64(img.width) - crop_w) * 0.5
		oy := (f64(img.height) - crop_h) * 0.5
		sx_scale := if dst_w > 1 { (crop_w - 1.0) / f64(dst_w - 1) } else { 0.0 }
		sy_scale := if dst_h > 1 { (crop_h - 1.0) / f64(dst_h - 1) } else { 0.0 }
		for y := 0; y < dst_h; y++ {
			fy := oy + f64(y) * math.max(0.0, sy_scale)
			for x := 0; x < dst_w; x++ {
				fx := ox + f64(x) * math.max(0.0, sx_scale)
				dst_base := (y * dst_w + x) * ch
				for c := 0; c < ch; c++ {
					out[dst_base + c] = sample_bilinear_pixel(img, fx, fy, c)
				}
			}
		}
		return core.DecodedPixels{
			pixels:   out
			width:    dst_w
			height:   dst_h
			channels: ch
			mime:     img.mime
		}
	}
	if ch >= 4 {
		for i := 0; i < dst_w * dst_h; i++ {
			out[i * ch + 3] = 255
		}
	}
	mut fit_w := dst_w
	mut fit_h := dst_h
	if src_aspect > dst_aspect {
		fit_h = int(math.max(1.0, math.round(f64(dst_w) / src_aspect)))
	} else {
		fit_w = int(math.max(1.0, math.round(f64(dst_h) * src_aspect)))
	}
	pad_x := (dst_w - fit_w) / 2
	pad_y := (dst_h - fit_h) / 2
	sx_scale := if fit_w > 1 { f64(img.width - 1) / f64(fit_w - 1) } else { 0.0 }
	sy_scale := if fit_h > 1 { f64(img.height - 1) / f64(fit_h - 1) } else { 0.0 }
	for y := 0; y < fit_h; y++ {
		fy := f64(y) * sy_scale
		dy := pad_y + y
		for x := 0; x < fit_w; x++ {
			fx := f64(x) * sx_scale
			dx := pad_x + x
			dst_base := (dy * dst_w + dx) * ch
			for c := 0; c < ch; c++ {
				out[dst_base + c] = sample_bilinear_pixel(img, fx, fy, c)
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    dst_w
		height:   dst_h
		channels: ch
		mime:     img.mime
	}
}

pub fn pad_pixels_replicate(src &core.DecodedPixels, target_w int, target_h int) core.DecodedPixels {
	if src.width == target_w && src.height == target_h {
		return core.DecodedPixels{
			pixels:   src.pixels.clone()
			width:    src.width
			height:   src.height
			channels: src.channels
			mime:     src.mime
		}
	}
	ch := src.channels
	mut out := []u8{len: target_w * target_h * ch}
	for y := 0; y < target_h; y++ {
		sy := if y < src.height { y } else { src.height - 1 }
		for x := 0; x < target_w; x++ {
			sx := if x < src.width { x } else { src.width - 1 }
			src_off := (sy * src.width + sx) * ch
			dst_off := (y * target_w + x) * ch
			for c := 0; c < ch; c++ {
				out[dst_off + c] = src.pixels[src_off + c]
			}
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

pub fn pad_encoded_images_replicate(imgs []core.EncodedImage, target_w int, target_h int) ![]core.EncodedImage {
	if imgs.len == 0 {
		return imgs
	}
	mut out := []core.EncodedImage{cap: imgs.len}
	for im in imgs {
		dec := decode_image(im.data)!
		if dec.width == target_w && dec.height == target_h {
			out << im
			continue
		}
		padded := pad_pixels_replicate(&dec, target_w, target_h)
		out << encode_image(padded.pixels, padded.width, padded.height, padded.channels,
			im.format, 90, im.seed)!
	}
	return out
}

pub fn aspect_cover_crop_box(src_w int, src_h int, dst_w int, dst_h int) core.InpaintCropBox {
	if src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 {
		return core.InpaintCropBox{
			x: 0
			y: 0
			w: if src_w > 0 { src_w } else { 1 }
			h: if src_h > 0 { src_h } else { 1 }
		}
	}
	lhs := i64(src_w) * i64(dst_h)
	rhs := i64(dst_w) * i64(src_h)
	if lhs == rhs {
		return core.InpaintCropBox{ x: 0, y: 0, w: src_w, h: src_h }
	}
	if lhs > rhs {
		raw_w := int((i64(src_h) * i64(dst_w) + i64(dst_h) / 2) / i64(dst_h))
		crop_w := mask_clamp_int(raw_w, 1, src_w)
		return core.InpaintCropBox{ x: (src_w - crop_w) / 2, y: 0, w: crop_w, h: src_h }
	}
	raw_h := int((i64(src_w) * i64(dst_h) + i64(dst_w) / 2) / i64(dst_w))
	crop_h := mask_clamp_int(raw_h, 1, src_h)
	return core.InpaintCropBox{ x: 0, y: (src_h - crop_h) / 2, w: src_w, h: crop_h }
}

pub fn aspect_contain_fit_rect(src_w int, src_h int, dst_w int, dst_h int) core.InpaintCropBox {
	if src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 {
		return core.InpaintCropBox{
			x: 0
			y: 0
			w: if dst_w > 0 { dst_w } else { 1 }
			h: if dst_h > 0 { dst_h } else { 1 }
		}
	}
	lhs := i64(src_w) * i64(dst_h)
	rhs := i64(dst_w) * i64(src_h)
	if lhs >= rhs {
		raw_h := int((i64(dst_w) * i64(src_h) + i64(src_w) / 2) / i64(src_w))
		fit_h := mask_clamp_int(raw_h, 1, dst_h)
		return core.InpaintCropBox{ x: 0, y: (dst_h - fit_h) / 2, w: dst_w, h: fit_h }
	}
	raw_w := int((i64(dst_h) * i64(src_w) + i64(src_h) / 2) / i64(src_h))
	fit_w := mask_clamp_int(raw_w, 1, dst_w)
	return core.InpaintCropBox{ x: (dst_w - fit_w) / 2, y: 0, w: fit_w, h: dst_h }
}

pub fn crop_pixels_checked(img &core.DecodedPixels, box core.InpaintCropBox) !core.DecodedPixels {
	if img == unsafe { nil } {
		return error('crop_pixels_checked: img must be non-nil')
	}
	if img.width <= 0 || img.height <= 0 || img.channels !in [1, 2, 3, 4] {
		return error('crop_pixels_checked: invalid image ${img.width}x${img.height}x${img.channels}')
	}
	expected := i64(img.width) * i64(img.height) * i64(img.channels)
	if i64(img.pixels.len) != expected {
		return error('crop_pixels_checked: buffer length mismatch: got ${img.pixels.len}, expected ${expected}')
	}
	if box.x < 0 || box.y < 0 || box.w <= 0 || box.h <= 0 || box.x + box.w > img.width
		|| box.y + box.h > img.height {
		return error('crop_pixels_checked: box (${box.x},${box.y} ${box.w}x${box.h}) out of bounds for ${img.width}x${img.height}')
	}
	ch := img.channels
	row_bytes := box.w * ch
	mut out := []u8{len: box.h * row_bytes}
	for dy := 0; dy < box.h; dy++ {
		src_off := ((box.y + dy) * img.width + box.x) * ch
		dst_off := dy * row_bytes
		unsafe {
			vmemcpy(&out[dst_off], &img.pixels[src_off], row_bytes)
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    box.w
		height:   box.h
		channels: ch
		mime:     img.mime
	}
}

pub fn crop_control_maps_for_box(ctrl_maps []core.EncodedImage, box core.InpaintCropBox, img_w int, img_h int) ![]core.EncodedImage {
	if ctrl_maps.len == 0 {
		return ctrl_maps
	}
	mut out := []core.EncodedImage{cap: ctrl_maps.len}
	for cm in ctrl_maps {
		dec := decode_image(cm.data)!
		clamped := if dec.width == img_w && dec.height == img_h {
			box
		} else {
			sx := f64(dec.width) / f64(img_w)
			sy := f64(dec.height) / f64(img_h)
			cx := mask_clamp_int(int(f64(box.x) * sx), 0, dec.width - 1)
			cy := mask_clamp_int(int(f64(box.y) * sy), 0, dec.height - 1)
			core.InpaintCropBox{
				x: cx
				y: cy
				w: mask_clamp_int(int(f64(box.w) * sx), 1, dec.width - cx)
				h: mask_clamp_int(int(f64(box.h) * sy), 1, dec.height - cy)
			}
		}
		cropped := crop_pixels(&dec, clamped)!
		out << encode_image(cropped.pixels, cropped.width, cropped.height, cropped.channels,
			cm.format, 100, cm.seed)!
	}
	return out
}

pub fn prepare_tiled_upscale_tile(tile_px core.DecodedPixels, spec core.TileSpec, work_mask ?core.DecodedPixels, work_ctrl_maps []core.EncodedImage, canvas_w int, canvas_h int, arch core.DiffusionArch) !(core.DecodedPixels, ?core.DecodedPixels, []core.EncodedImage, bool) {
	t_box := core.InpaintCropBox{ x: spec.x, y: spec.y, w: spec.w, h: spec.h }
	mut t_mask := work_mask
	if wm := work_mask {
		mask_validate_decoded(&wm, 'work_mask')!
		fit_m := if wm.width != canvas_w || wm.height != canvas_h {
			mask_resize_bilinear(&wm, canvas_w, canvas_h)
		} else {
			wm
		}
		mask_validate_decoded(&fit_m, 'work_mask')!
		t_mask = crop_pixels(&fit_m, t_box)!
	}
	mut t_ctrl := crop_control_maps_for_box(work_ctrl_maps, t_box, canvas_w, canvas_h)!
	align := core.arch_pixel_stride(arch)
	pad_w := ((tile_px.width + align - 1) / align) * align
	pad_h := ((tile_px.height + align - 1) / align) * align
	need_pad := pad_w != tile_px.width || pad_h != tile_px.height
	gen_px := if need_pad { pad_pixels_replicate(&tile_px, pad_w, pad_h) } else { tile_px }
	if need_pad {
		if tm := t_mask {
			t_mask = pad_pixels_replicate(&tm, pad_w, pad_h)
		}
		t_ctrl = pad_encoded_images_replicate(t_ctrl, pad_w, pad_h)!
	}
	return gen_px, t_mask, t_ctrl, need_pad
}
