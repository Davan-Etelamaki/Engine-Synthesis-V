module diffusion

import math

// CropSizingMode selects how the context-expanded crop rectangle is sized
// before stride alignment.
enum CropSizingMode {
	native
	target_fit
	min_bound
}

// ContextCropConfig configures mask conditioning, context expansion, sizing,
// and stride alignment for local crop-and-stitch inpainting.
struct ContextCropConfig {
	expand_pixels       int            = 32
	expand_factor       f32            = 1.25
	fill_enclosed_holes bool           = true
	hipass_cutoff       f32            = 0.08
	sizing_mode         CropSizingMode = .target_fit
	target_w            int
	target_h            int
	stride              int = 64
}

// ContextStitchRecord captures the original canvas dimensions, optional border
// offset, aligned crop box, and blend alpha mask needed to stitch a denoised
// patch back onto the source image.
struct ContextStitchRecord {
	orig_w        int
	orig_h        int
	canvas_orig_x int
	canvas_orig_y int
	crop_x        int
	crop_y        int
	crop_w        int
	crop_h        int
	blend_mask    DecodedPixels
}

// DualMaskResult holds independently feathered masks for internal noise
// blending and external full-resolution paste-back compositing.
struct DualMaskResult {
	noise_mask DecodedPixels
	paste_mask DecodedPixels
}

const hole_fill_thresholds = [255, 247, 230, 204, 153, 102, 51, 25]

// fill_enclosed_mask_holes performs border flood-fill across descending mask
// intensity thresholds and max-merges any interior pixels unreachable from the
// image perimeter so enclosed gaps inside a painted mask are filled cleanly.
fn fill_enclosed_mask_holes(gray []u8, w int, h int) []u8 {
	n := w * h
	if w <= 0 || h <= 0 || gray.len != n {
		return gray.clone()
	}
	mut out := gray.clone()
	mut stamp := []int{len: n}
	mut queue := []int{cap: n}
	for ti, thresh in hole_fill_thresholds {
		gen := ti + 1
		queue.clear()
		// Seed border pixels strictly below threshold.
		for x := 0; x < w; x++ {
			if int(gray[x]) < thresh && stamp[x] != gen {
				stamp[x] = gen
				queue << x
			}
			bot := (h - 1) * w + x
			if int(gray[bot]) < thresh && stamp[bot] != gen {
				stamp[bot] = gen
				queue << bot
			}
		}
		for y := 1; y < h - 1; y++ {
			left := y * w
			if int(gray[left]) < thresh && stamp[left] != gen {
				stamp[left] = gen
				queue << left
			}
			right := y * w + (w - 1)
			if int(gray[right]) < thresh && stamp[right] != gen {
				stamp[right] = gen
				queue << right
			}
		}
		// Iterative 4-connected BFS from border.
		mut head := 0
		for head < queue.len {
			idx := queue[head]
			head++
			x := idx % w
			y := idx / w
			if x > 0 {
				nb := idx - 1
				if int(gray[nb]) < thresh && stamp[nb] != gen {
					stamp[nb] = gen
					queue << nb
				}
			}
			if x + 1 < w {
				nb := idx + 1
				if int(gray[nb]) < thresh && stamp[nb] != gen {
					stamp[nb] = gen
					queue << nb
				}
			}
			if y > 0 {
				nb := idx - w
				if int(gray[nb]) < thresh && stamp[nb] != gen {
					stamp[nb] = gen
					queue << nb
				}
			}
			if y + 1 < h {
				nb := idx + w
				if int(gray[nb]) < thresh && stamp[nb] != gen {
					stamp[nb] = gen
					queue << nb
				}
			}
		}
		t_u8 := u8(thresh)
		for i := 0; i < n; i++ {
			if stamp[i] != gen && out[i] < t_u8 {
				out[i] = t_u8
			}
		}
	}
	return out
}

// hole_fill_box_blur_rgb_pass runs a single separable sliding-window box blur
// on the first 3 color channels of buf using caller-provided tmp scratch.
fn hole_fill_box_blur_rgb_pass(mut buf []f32, mut tmp []f32, w int, h int, ch int, radius int) {
	if radius <= 0 {
		return
	}
	win := f32(2 * radius + 1)
	inv_win := f32(1.0) / win
	rgb_ch := 3
	// Horizontal pass.
	for y := 0; y < h; y++ {
		row := y * w
		for c := 0; c < rgb_ch; c++ {
			mut sum := f32(0.0)
			for k := -radius; k <= radius; k++ {
				sx := mask_clamp_int(k, 0, w - 1)
				sum += buf[(row + sx) * ch + c]
			}
			for x := 0; x < w; x++ {
				tmp[(row + x) * ch + c] = sum * inv_win
				sub_x := mask_clamp_int(x - radius, 0, w - 1)
				add_x := mask_clamp_int(x + radius + 1, 0, w - 1)
				sum += buf[(row + add_x) * ch + c] - buf[(row + sub_x) * ch + c]
			}
		}
	}
	// Cache-blocked vertical pass.
	tile_x := 32
	for xb := 0; xb < w; xb += tile_x {
		x_end := if xb + tile_x < w { xb + tile_x } else { w }
		for x := xb; x < x_end; x++ {
			for c := 0; c < rgb_ch; c++ {
				mut sum := f32(0.0)
				for k := -radius; k <= radius; k++ {
					sy := mask_clamp_int(k, 0, h - 1)
					sum += tmp[(sy * w + x) * ch + c]
				}
				for y := 0; y < h; y++ {
					buf[(y * w + x) * ch + c] = sum * inv_win
					sub_y := mask_clamp_int(y - radius, 0, h - 1)
					add_y := mask_clamp_int(y + radius + 1, 0, h - 1)
					sum += tmp[(add_y * w + x) * ch + c] - tmp[(sub_y * w + x) * ch + c]
				}
			}
		}
	}
}

// apply_multiscale_hole_fill propagates surrounding unmasked colors into masked
// regions (mask_gray >= 127) via descending separable box-blur radii, restoring
// unmasked pixels after every pass so bright or dark halos do not bleed inward.
fn apply_multiscale_hole_fill(rgb &DecodedPixels, mask_gray []u8) !DecodedPixels {
	mask_validate_decoded(rgb, 'apply_multiscale_hole_fill rgb')!
	n := rgb.width * rgb.height
	if mask_gray.len != n {
		return error('apply_multiscale_hole_fill: mask length ${mask_gray.len} != expected ${n}')
	}
	w := rgb.width
	h := rgb.height
	ch := rgb.channels
	rgb_ch := 3
	// Compute mean of unmasked pixels to seed masked interior cleanly.
	mut mean_r := f64(0.0)
	mut mean_g := f64(0.0)
	mut mean_b := f64(0.0)
	mut unmasked_count := i64(0)
	for i := 0; i < n; i++ {
		if mask_gray[i] < 127 {
			off := i * ch
			mean_r += f64(rgb.pixels[off])
			mean_g += f64(rgb.pixels[off + 1])
			mean_b += f64(rgb.pixels[off + 2])
			unmasked_count++
		}
	}
	if unmasked_count == 0 || unmasked_count == i64(n) {
		return DecodedPixels{
			pixels:   rgb.pixels.clone()
			width:    w
			height:   h
			channels: ch
			mime:     rgb.mime
		}
	}
	inv_cnt := f64(1.0) / f64(unmasked_count)
	init_r := f32(mean_r * inv_cnt)
	init_g := f32(mean_g * inv_cnt)
	init_b := f32(mean_b * inv_cnt)

	mut work := []f32{len: n * ch}
	mut tmp := []f32{len: n * ch}
	for i := 0; i < n; i++ {
		off := i * ch
		if mask_gray[i] < 127 {
			work[off] = f32(rgb.pixels[off])
			work[off + 1] = f32(rgb.pixels[off + 1])
			work[off + 2] = f32(rgb.pixels[off + 2])
		} else {
			work[off] = init_r
			work[off + 1] = init_g
			work[off + 2] = init_b
		}
		if ch == 4 {
			work[off + 3] = f32(rgb.pixels[off + 3])
		}
	}

	min_dim := if w < h { w } else { h }
	mut radius := mask_clamp_int(min_dim / 4, 1, 64)
	// Snap starting radius down to a power of two for deterministic multi-scale descent.
	mut pow_r := 1
	for pow_r * 2 <= radius {
		pow_r *= 2
	}
	radius = pow_r
	for radius >= 1 {
		hole_fill_box_blur_rgb_pass(mut work, mut tmp, w, h, ch, radius)
		// Restore original unmasked pixels after each scale pass to prevent halo drift.
		for i := 0; i < n; i++ {
			if mask_gray[i] < 127 {
				off := i * ch
				work[off] = f32(rgb.pixels[off])
				work[off + 1] = f32(rgb.pixels[off + 1])
				work[off + 2] = f32(rgb.pixels[off + 2])
			}
		}
		if radius == 1 {
			break
		}
		radius /= 2
	}

	mut out := []u8{len: n * ch}
	for i := 0; i < n; i++ {
		off := i * ch
		if mask_gray[i] < 127 {
			for c := 0; c < rgb_ch; c++ {
				out[off + c] = rgb.pixels[off + c]
			}
		} else {
			for c := 0; c < rgb_ch; c++ {
				out[off + c] = mask_clamp_u8_f32(work[off + c])
			}
		}
		if ch == 4 {
			out[off + 3] = rgb.pixels[off + 3]
		}
	}
	return DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: ch
		mime:     rgb.mime
	}
}

// shift_span_within shifts [lo, hi) back into [0, limit] when one side overflows,
// recovering context margin on the opposite edge before clamping.
fn shift_span_within(lo int, hi int, limit int) (int, int) {
	mut a := lo
	mut b := hi
	if a < 0 {
		b += -a
		a = 0
	}
	if b > limit {
		a -= b - limit
		b = limit
	}
	if a < 0 {
		a = 0
	}
	if b < a {
		b = a
	}
	return a, b
}

// reflect_pad_index maps an out-of-bounds 1D coordinate back into [0, n - 1]
// using mirror reflection without repeating edge pixels when n > 1.
fn reflect_pad_index(idx int, n int) int {
	if n <= 1 {
		return 0
	}
	mut i := idx
	period := 2 * (n - 1)
	if i < 0 {
		i = -i
	}
	i = i % period
	if i >= n {
		i = period - i
	}
	return i
}

// gaussian_feather_mask_gray applies a separable 1D Gaussian blur with
// sigma = max(0.5, feather_px * 0.25) and reflect boundary padding.
fn gaussian_feather_mask_gray(gray []u8, w int, h int, feather_px int) []u8 {
	n := w * h
	if w <= 0 || h <= 0 || gray.len != n || feather_px <= 0 {
		return gray.clone()
	}
	raw_sigma := f64(feather_px) * 0.25
	sigma := if raw_sigma > 0.5 { raw_sigma } else { 0.5 }
	mut radius := int(math.ceil(sigma * 3.0))
	if radius < 1 {
		radius = 1
	}
	klen := 2 * radius + 1
	mut kernel := []f64{len: klen}
	denom := 2.0 * sigma * sigma
	mut ksum := 0.0
	for k := -radius; k <= radius; k++ {
		wgt := math.exp(-f64(k * k) / denom)
		kernel[k + radius] = wgt
		ksum += wgt
	}
	inv_sum := if ksum > 0.0 { 1.0 / ksum } else { 1.0 }
	for i := 0; i < klen; i++ {
		kernel[i] *= inv_sum
	}
	// Horizontal pass into f32 buffer to preserve precision across separable passes.
	mut tmp := []f32{len: n}
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			mut acc := 0.0
			for k := -radius; k <= radius; k++ {
				sx := reflect_pad_index(x + k, w)
				acc += f64(gray[row + sx]) * kernel[k + radius]
			}
			tmp[row + x] = f32(acc)
		}
	}
	// Vertical pass.
	mut out := []u8{len: n}
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			mut acc := 0.0
			for k := -radius; k <= radius; k++ {
				sy := reflect_pad_index(y + k, h)
				acc += f64(tmp[sy * w + x]) * kernel[k + radius]
			}
			out[row + x] = mask_clamp_u8_f32(f32(acc))
		}
	}
	return out
}

// compute_context_crop_box filters low-level mask dust, optionally fills
// enclosed holes, applies symmetric context expansion with edge-shift recovery,
// grows the box per sizing_mode, and aligns the rectangle outward to stride.
fn compute_context_crop_box(mask_gray []u8, img_w int, img_h int, cfg &ContextCropConfig) ContextStitchRecord {
	n := img_w * img_h
	if img_w <= 0 || img_h <= 0 || mask_gray.len != n {
		safe_w := if img_w > 0 { img_w } else { 0 }
		safe_h := if img_h > 0 { img_h } else { 0 }
		return ContextStitchRecord{
			orig_w:     safe_w
			orig_h:     safe_h
			crop_w:     safe_w
			crop_h:     safe_h
			blend_mask: mask_expand_gray_to_rgb([]u8{len: safe_w * safe_h}, safe_w, safe_h)
		}
	}
	mut work := mask_gray.clone()
	// High-pass dust cutoff removes faint stray specks below hipass_cutoff.
	if cfg.hipass_cutoff > 0.0 {
		cutoff := if cfg.hipass_cutoff >= 1.0 {
			f32(1.0)
		} else {
			cfg.hipass_cutoff
		}
		cutoff_u8 := u8(mask_clamp_int(int(math.floor(f64(cutoff * f32(255.0)))), 0, 255))
		for i := 0; i < n; i++ {
			if work[i] <= cutoff_u8 {
				work[i] = 0
			}
		}
	}
	if cfg.fill_enclosed_holes {
		work = fill_enclosed_mask_holes(work, img_w, img_h)
	}
	mut min_x := img_w
	mut min_y := img_h
	mut max_x := -1
	mut max_y := -1
	for y := 0; y < img_h; y++ {
		row := y * img_w
		for x := 0; x < img_w; x++ {
			if work[row + x] > 0 {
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
	stride := if cfg.stride > 1 { cfg.stride } else { 1 }
	if max_x < min_x || max_y < min_y {
		ax, aw := align_crop_span(0, img_w - 1, img_w, stride)
		ay, ah := align_crop_span(0, img_h - 1, img_h, stride)
		return ContextStitchRecord{
			orig_w:     img_w
			orig_h:     img_h
			crop_x:     ax
			crop_y:     ay
			crop_w:     aw
			crop_h:     ah
			blend_mask: mask_expand_gray_to_rgb(work, img_w, img_h)
		}
	}
	bw := max_x - min_x + 1
	bh := max_y - min_y + 1
	factor := if is_finite_f32(cfg.expand_factor) && cfg.expand_factor > 1.0 {
		cfg.expand_factor
	} else {
		f32(1.0)
	}
	extra_px := if cfg.expand_pixels > 0 { cfg.expand_pixels } else { 0 }
	pad_x := int(math.ceil(f64(bw) * f64(factor - f32(1.0)) * 0.5)) + extra_px
	pad_y := int(math.ceil(f64(bh) * f64(factor - f32(1.0)) * 0.5)) + extra_px
	mut x0, mut x1 := shift_span_within(min_x - pad_x, max_x + 1 + pad_x, img_w)
	mut y0, mut y1 := shift_span_within(min_y - pad_y, max_y + 1 + pad_y, img_h)

	mut cw := x1 - x0
	mut ch := y1 - y0
	match cfg.sizing_mode {
		.native {}
		.target_fit {
			if cfg.target_w > 0 && cfg.target_h > 0 && cw > 0 && ch > 0 {
				target_ar := f64(cfg.target_w) / f64(cfg.target_h)
				cur_ar := f64(cw) / f64(ch)
				if cur_ar < target_ar {
					want_w := int(math.ceil(f64(ch) * target_ar))
					grow_w := if want_w > img_w { img_w } else { want_w }
					if grow_w > cw {
						add_l := (grow_w - cw) / 2
						add_r := (grow_w - cw) - add_l
						x0, x1 = shift_span_within(x0 - add_l, x1 + add_r, img_w)
						cw = x1 - x0
					}
				} else if cur_ar > target_ar {
					want_h := int(math.ceil(f64(cw) / target_ar))
					grow_h := if want_h > img_h { img_h } else { want_h }
					if grow_h > ch {
						add_t := (grow_h - ch) / 2
						add_b := (grow_h - ch) - add_t
						y0, y1 = shift_span_within(y0 - add_t, y1 + add_b, img_h)
						ch = y1 - y0
					}
				}
			}
		}
		.min_bound {
			if cfg.target_w > 0 && cw < cfg.target_w {
				want_w := if cfg.target_w > img_w { img_w } else { cfg.target_w }
				add_l := (want_w - cw) / 2
				add_r := (want_w - cw) - add_l
				x0, x1 = shift_span_within(x0 - add_l, x1 + add_r, img_w)
				cw = x1 - x0
			}
			if cfg.target_h > 0 && ch < cfg.target_h {
				want_h := if cfg.target_h > img_h { img_h } else { cfg.target_h }
				add_t := (want_h - ch) / 2
				add_b := (want_h - ch) - add_t
				y0, y1 = shift_span_within(y0 - add_t, y1 + add_b, img_h)
				ch = y1 - y0
			}
		}
	}

	ax, aw := align_crop_span(x0, x1 - 1, img_w, stride)
	ay, ah := align_crop_span(y0, y1 - 1, img_h, stride)
	return ContextStitchRecord{
		orig_w:     img_w
		orig_h:     img_h
		crop_x:     ax
		crop_y:     ay
		crop_w:     aw
		crop_h:     ah
		blend_mask: mask_expand_gray_to_rgb(work, img_w, img_h)
	}
}

// stitch_context_crop resizes patch to the recorded crop box, slices any
// border padding encoded by canvas_orig_x/y, and performs a single-pass alpha
// blend through rec.blend_mask while keeping pixels outside the box bit-exact.
fn stitch_context_crop(base &DecodedPixels, patch &DecodedPixels, rec &ContextStitchRecord) !DecodedPixels {
	mask_validate_decoded(base, 'stitch_context_crop base')!
	mask_validate_decoded(patch, 'stitch_context_crop patch')!
	mask_validate_decoded(&rec.blend_mask, 'stitch_context_crop blend_mask')!
	if rec.orig_w != base.width || rec.orig_h != base.height {
		return error('stitch_context_crop: record dims ${rec.orig_w}x${rec.orig_h} != base dims ${base.width}x${base.height}')
	}
	if rec.blend_mask.width != base.width || rec.blend_mask.height != base.height {
		return error('stitch_context_crop: blend_mask dims ${rec.blend_mask.width}x${rec.blend_mask.height} != base dims ${base.width}x${base.height}')
	}
	if rec.crop_x < 0 || rec.crop_y < 0 || rec.crop_w <= 0 || rec.crop_h <= 0
		|| rec.crop_x + rec.crop_w > base.width || rec.crop_y + rec.crop_h > base.height {
		return error('stitch_context_crop: crop (${rec.crop_x},${rec.crop_y} ${rec.crop_w}x${rec.crop_h}) out of bounds for ${base.width}x${base.height}')
	}
	mut effective_patch := DecodedPixels{
		pixels:   patch.pixels.clone()
		width:    patch.width
		height:   patch.height
		channels: patch.channels
		mime:     patch.mime
	}
	if rec.canvas_orig_x > 0 || rec.canvas_orig_y > 0 {
		sx := mask_clamp_int(rec.canvas_orig_x, 0, patch.width - 1)
		sy := mask_clamp_int(rec.canvas_orig_y, 0, patch.height - 1)
		sw := patch.width - sx * 2
		sh := patch.height - sy * 2
		if sw > 0 && sh > 0 {
			effective_patch = crop_pixels(patch, InpaintCropBox{
				x: sx
				y: sy
				w: sw
				h: sh
			})!
		}
	}
	fit_patch := mask_resize_bilinear(&effective_patch, rec.crop_w, rec.crop_h)
	gray := mask_extract_gray(&rec.blend_mask)
	ch := base.channels
	pch := fit_patch.channels
	mut out := base.pixels.clone()
	for dy := 0; dy < rec.crop_h; dy++ {
		by := rec.crop_y + dy
		for dx := 0; dx < rec.crop_w; dx++ {
			bx := rec.crop_x + dx
			alpha_u8 := gray[by * base.width + bx]
			if alpha_u8 == 0 {
				continue
			}
			alpha := f32(alpha_u8) / f32(255.0)
			inv_a := f32(1.0) - alpha
			b_off := (by * base.width + bx) * ch
			p_off := (dy * rec.crop_w + dx) * pch
			for c := 0; c < ch; c++ {
				if c == 3 && pch < 4 {
					continue
				}
				pv := if c < pch { f32(fit_patch.pixels[p_off + c]) } else { f32(255.0) }
				out[b_off + c] = mask_clamp_u8_f32(f32(base.pixels[b_off + c]) * inv_a + pv * alpha)
			}
		}
	}
	return DecodedPixels{
		pixels:   out
		width:    base.width
		height:   base.height
		channels: ch
		mime:     base.mime
	}
}

// build_dual_inpaint_masks applies optional hole filling and a single shared
// separable dilation/erosion pass before independently Gaussian-feathering the
// internal noise mask and external paste-back mask.
fn build_dual_inpaint_masks(raw &DecodedPixels, dilation_px int, latent_feather_px int, paste_feather_px int, invert bool, fill_holes bool) !DualMaskResult {
	mask_validate_decoded(raw, 'build_dual_inpaint_masks raw')!
	w := raw.width
	h := raw.height
	mut gray := mask_extract_gray(raw)
	if fill_holes {
		gray = fill_enclosed_mask_holes(gray, w, h)
	}
	dil := mask_clamp_int(dilation_px, -64, 64)
	if dil > 0 {
		gray = mask_morph_separable(gray, w, h, dil, true)
	} else if dil < 0 {
		gray = mask_morph_separable(gray, w, h, -dil, false)
	}
	l_fea := mask_clamp_int(latent_feather_px, 0, 128)
	p_fea := mask_clamp_int(paste_feather_px, 0, 128)
	mut noise_gray := gaussian_feather_mask_gray(gray, w, h, l_fea)
	mut paste_gray := gaussian_feather_mask_gray(gray, w, h, p_fea)
	if invert {
		for i := 0; i < noise_gray.len; i++ {
			noise_gray[i] = u8(255 - int(noise_gray[i]))
			paste_gray[i] = u8(255 - int(paste_gray[i]))
		}
	}
	return DualMaskResult{
		noise_mask: mask_expand_gray_to_rgb(noise_gray, w, h)
		paste_mask: mask_expand_gray_to_rgb(paste_gray, w, h)
	}
}

fn uses_context_inpaint_setup(req &ImageEditRequest) bool {
	return req.latent_feather_px >= 0 || req.paste_feather_px >= 0
		|| req.context_expand_factor > 1.0
}

// engine_apply_context_inpaint_setup builds dual feathered masks, runs multi-scale
// hole fill over masked pixels, and computes an aligned context crop record when enabled.
fn engine_apply_context_inpaint_setup(init_px &DecodedPixels, raw_mask &DecodedPixels, req &ImageEditRequest, stride int) !(DecodedPixels, DecodedPixels, ContextStitchRecord, InpaintCropBox, bool) {
	l_fea := if req.latent_feather_px >= 0 { req.latent_feather_px } else { req.mask_feather }
	p_fea := if req.paste_feather_px >= 0 { req.paste_feather_px } else { req.mask_feather }
	dual := build_dual_inpaint_masks(raw_mask, req.mask_expand, l_fea, p_fea, req.invert_mask,
		true)!
	noise_mask := if dual.noise_mask.width != init_px.width
		|| dual.noise_mask.height != init_px.height {
		mask_resize_with_mode(&dual.noise_mask, init_px.width, init_px.height, req.resize_mode)
	} else {
		dual.noise_mask
	}
	paste_mask := if dual.paste_mask.width != init_px.width
		|| dual.paste_mask.height != init_px.height {
		mask_resize_with_mode(&dual.paste_mask, init_px.width, init_px.height, req.resize_mode)
	} else {
		dual.paste_mask
	}
	noise_gray := mask_extract_gray(&noise_mask)
	// Keep init_px untouched for .original and .latent_noise so unmasked border
	// pixels inside the VAE receptive field are never corrupted by hole-fill.
	filled_init := if req.inpaint_fill == .fill_blur {
		apply_multiscale_hole_fill(init_px, noise_gray)!
	} else {
		DecodedPixels{
			pixels:   init_px.pixels.clone()
			width:    init_px.width
			height:   init_px.height
			channels: init_px.channels
			mime:     init_px.mime
		}
	}
	if !req.inpaint_full_res {
		return filled_init, noise_mask, ContextStitchRecord{}, InpaintCropBox{}, false
	}
	expand_px := if req.context_expand_pixels > 0 {
		req.context_expand_pixels
	} else {
		req.inpaint_full_res_padding
	}
	expand_fac := if req.context_expand_factor > 1.0 {
		req.context_expand_factor
	} else {
		f32(1.25)
	}
	rec := compute_context_crop_box(noise_gray, init_px.width, init_px.height, &ContextCropConfig{
		expand_pixels:       expand_px
		expand_factor:       expand_fac
		fill_enclosed_holes: true
		sizing_mode:         .target_fit
		target_w:            req.base.width
		target_h:            req.base.height
		stride:              stride
	})
	stitch_rec := ContextStitchRecord{
		...rec
		blend_mask: paste_mask
	}
	box := InpaintCropBox{ x: rec.crop_x, y: rec.crop_y, w: rec.crop_w, h: rec.crop_h }
	return filled_init, noise_mask, stitch_rec, box, true
}

fn engine_prepare_mask_and_fill(init_px &DecodedPixels, raw_mask &DecodedPixels, req &ImageEditRequest, stride int, base_seed i64) !(DecodedPixels, DecodedPixels, ContextStitchRecord, InpaintCropBox, bool) {
	if uses_context_inpaint_setup(req) {
		return engine_apply_context_inpaint_setup(init_px, raw_mask, req, stride)
	}
	mut pm := process_inpaint_mask(raw_mask, req.mask_expand, req.mask_feather, req.invert_mask)!
	if pm.width != init_px.width || pm.height != init_px.height {
		pm = mask_resize_with_mode(&pm, init_px.width, init_px.height, req.resize_mode)
	}
	filled := apply_inpaint_fill(init_px, &pm, req.inpaint_fill, base_seed)!
	return filled, pm, ContextStitchRecord{}, InpaintCropBox{}, false
}
