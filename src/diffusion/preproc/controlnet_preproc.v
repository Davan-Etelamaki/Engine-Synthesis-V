module preproc

import cuda
import math
import diffusion.core
import diffusion.imaging

// all_preprocessors returns metadata for every supported conditioning preprocessor.
pub fn all_preprocessors() []core.PreprocessorInfo {
	return [
		preprocess_info(.none),
		preprocess_info(.canny),
		preprocess_info(.scribble),
		preprocess_info(.sketch),
		preprocess_info(.softedge),
		preprocess_info(.lineart),
		preprocess_info(.xdog),
		preprocess_info(.tile),
		preprocess_info(.invert),
		preprocess_info(.threshold),
		preprocess_info(.mlsd),
		preprocess_info(.normal),
		preprocess_info(.depth),
		preprocess_info(.openpose),
		preprocess_info(.seg),
	]
}

// preprocess_info returns static metadata for a single PreprocessorKind.
pub fn preprocess_info(kind core.PreprocessorKind) core.PreprocessorInfo {
	return match kind {
		.none {
			core.PreprocessorInfo{
				kind:        .none
				name:        'none'
				description: 'Identity passthrough'
			}
		}
		.canny {
			core.PreprocessorInfo{
				kind:        .canny
				name:        'canny'
				description: 'Gaussian blur, Sobel gradient, NMS, and hysteresis edge map'
				uses_gpu:    true
			}
		}
		.scribble {
			core.PreprocessorInfo{
				kind:        .scribble
				name:        'scribble'
				description: 'Sobel edge thresholded and dilated binary stroke map'
				uses_gpu:    true
			}
		}
		.sketch {
			core.PreprocessorInfo{
				kind:        .sketch
				name:        'sketch'
				description: 'Inverted Sobel thresholded and dilated sketch map'
				uses_gpu:    true
			}
		}
		.softedge {
			core.PreprocessorInfo{
				kind:        .softedge
				name:        'softedge'
				description: 'Scharr gradient magnitude soft edge map'
				uses_gpu:    true
			}
		}
		.lineart {
			core.PreprocessorInfo{
				kind:        .lineart
				name:        'lineart'
				description: 'Difference-of-Gaussians line art map'
				uses_gpu:    true
			}
		}
		.xdog {
			core.PreprocessorInfo{
				kind:        .xdog
				name:        'xdog'
				description: 'Extended Difference-of-Gaussians edge line map (CPU)'
			}
		}
		.tile {
			core.PreprocessorInfo{
				kind:        .tile
				name:        'tile'
				description: 'Box-blurred RGB conditioning map'
				uses_gpu:    true
			}
		}
		.invert {
			core.PreprocessorInfo{
				kind:        .invert
				name:        'invert'
				description: 'Per-channel color inversion (CPU)'
			}
		}
		.threshold {
			core.PreprocessorInfo{
				kind:        .threshold
				name:        'threshold'
				description: 'Luminance binary thresholding (CPU)'
			}
		}
		.mlsd {
			core.PreprocessorInfo{
				kind:        .mlsd
				name:        'mlsd'
				description: 'Deterministic gradient-orientation line segment detector (CPU)'
			}
		}
		.normal {
			core.PreprocessorInfo{
				kind:                 .normal
				name:                 'normal'
				description:          'Tangent-space normal map (depth_to_normal_rgb when depth supplied, else requires normal head safetensors)'
				needs_neural_weights: true
			}
		}
		.depth {
			core.PreprocessorInfo{
				kind:                 .depth
				name:                 'depth'
				description:          'Monocular depth map (requires depth ViT safetensors weights)'
				needs_neural_weights: true
			}
		}
		.openpose {
			core.PreprocessorInfo{
				kind:                 .openpose
				name:                 'openpose'
				description:          'Multi-person skeleton pose map (requires pose net safetensors weights)'
				needs_neural_weights: true
			}
		}
		.seg {
			core.PreprocessorInfo{
				kind:                 .seg
				name:                 'seg'
				description:          '150-class semantic segmentation map (requires seg head safetensors weights)'
				needs_neural_weights: true
			}
		}
	}
}

// preproc_canny_scratch_len returns the FP32 scratch buffer element count for GPU Canny.
pub fn preproc_canny_scratch_len(h int, w int) !i64 {
	if h <= 0 || w <= 0 {
		return error('preproc_canny_scratch_len: invalid image dims ${w}x${h}')
	}
	return i64(h) * i64(w) * 3
}

// preprocess_rgb_gpu dispatches an RGB8 HxWx3 conditioning preprocessor on the GPU.
pub fn preprocess_rgb_gpu(kind core.PreprocessorKind, rgb_in &u8, rgb_out &u8, scratch_f32 &f32, h int, w int, params &core.PreprocParams, stream cuda.Stream) ! {
	if rgb_in == unsafe { nil } || rgb_out == unsafe { nil } {
		return error('preprocess_rgb_gpu: rgb_in and rgb_out must be non-nil')
	}
	if h <= 0 || w <= 0 {
		return error('preprocess_rgb_gpu: invalid image dims ${w}x${h}')
	}
	if params.dilate_radius < 0 || params.dilate_radius > 16 || params.blur_radius < 0
		|| params.blur_radius > 16 {
		return error('preprocess_rgb_gpu: radii must be in [0, 16]')
	}
	match kind {
		.none {
			bytes := u64(h) * u64(w) * 3
			rc := cuda.memcpy_async(voidptr(rgb_out), voidptr(rgb_in), bytes,
				cuda.cuda_memcpy_device_to_device, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(none): D2D copy failed rc=${rc}')
			}
		}
		.canny {
			if scratch_f32 == unsafe { nil } {
				return error('preprocess_rgb_gpu(canny): scratch_f32 must be non-nil')
			}
			if !core.is_finite_f32(params.low_thresh) || !core.is_finite_f32(params.high_thresh)
				|| params.low_thresh < 0.0 || params.high_thresh < params.low_thresh {
				return error('preprocess_rgb_gpu(canny): invalid thresholds low=${params.low_thresh} high=${params.high_thresh}')
			}
			rc := cuda.diff_preproc_canny_u8(rgb_in, rgb_out, scratch_f32, h, w,
				params.low_thresh, params.high_thresh, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(canny): es_diff_preproc_canny_u8 failed rc=${rc}')
			}
		}
		.scribble {
			inv_flag := if params.invert { 1 } else { 0 }
			rc := cuda.diff_preproc_scribble_u8(rgb_in, rgb_out, h, w, inv_flag,
				params.dilate_radius, params.threshold, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(scribble): es_diff_preproc_scribble_u8 failed rc=${rc}')
			}
		}
		.sketch {
			rc := cuda.diff_preproc_scribble_u8(rgb_in, rgb_out, h, w, 1, params.dilate_radius,
				params.threshold, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(sketch): es_diff_preproc_scribble_u8 failed rc=${rc}')
			}
		}
		.softedge {
			if !core.is_finite_f32(params.gain) || params.gain < 0.0 {
				return error('preprocess_rgb_gpu(softedge): invalid gain=${params.gain}')
			}
			rc := cuda.diff_preproc_softedge_u8(rgb_in, rgb_out, h, w, params.gain, 0, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(softedge): es_diff_preproc_softedge_u8 failed rc=${rc}')
			}
		}
		.lineart {
			if !core.is_finite_f32(params.gain) || params.gain < 0.0 {
				return error('preprocess_rgb_gpu(lineart): invalid gain=${params.gain}')
			}
			rc := cuda.diff_preproc_softedge_u8(rgb_in, rgb_out, h, w, params.gain, 1, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(lineart): es_diff_preproc_softedge_u8 failed rc=${rc}')
			}
		}
		.tile {
			rc := cuda.diff_preproc_tile_u8(rgb_in, rgb_out, h, w, params.blur_radius, stream)
			if rc != 0 {
				return error('preprocess_rgb_gpu(tile): es_diff_preproc_tile_u8 failed rc=${rc}')
			}
		}
		.invert, .threshold, .mlsd, .xdog {
			return error('preprocess_rgb_gpu: kind ${kind} has no GPU kernel; use preprocess_rgb_cpu')
		}
		.depth {
			return error('preprocess_rgb_gpu(depth): neural depth safetensors weights required (use load_depth_weights + depth_preprocess_rgb)')
		}
		.openpose {
			return error('preprocess_rgb_gpu(openpose): neural pose safetensors weights required (use load_pose_net_weights + pose_net_forward)')
		}
		.normal {
			return error('preprocess_rgb_gpu(normal): neural normal head safetensors weights required (use load_normal_head_weights) or supply depth map via preprocess_rgb_cpu with normal_from_depth=true')
		}
		.seg {
			return error('preprocess_rgb_gpu(seg): neural segmentation head safetensors weights required (use load_seg_head_weights + seg_head_forward)')
		}
	}
}

pub fn clamp_u8_f32(v f32) u8 {
	if v <= 0.0 {
		return 0
	}
	if v >= 255.0 {
		return 255
	}
	return u8(math.round(f64(v)))
}

fn rgb_luma_f32(rgb []u8, idx int) f32 {
	r := f32(rgb[idx])
	g := f32(rgb[idx + 1])
	b := f32(rgb[idx + 2])
	return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn build_gray_plane(rgb []u8, h int, w int) []f32 {
	mut gray := []f32{len: h * w}
	for y in 0 .. h {
		for x in 0 .. w {
			gray[y * w + x] = rgb_luma_f32(rgb, (y * w + x) * 3)
		}
	}
	return gray
}

fn sobel_at(gray []f32, h int, w int, y int, x int) (f32, f32) {
	ym := core.clamp_i(y - 1, 0, h - 1)
	yp := core.clamp_i(y + 1, 0, h - 1)
	xm := core.clamp_i(x - 1, 0, w - 1)
	xp := core.clamp_i(x + 1, 0, w - 1)
	tl := gray[ym * w + xm]
	tc := gray[ym * w + x]
	tr := gray[ym * w + xp]
	ml := gray[y * w + xm]
	mr := gray[y * w + xp]
	bl := gray[yp * w + xm]
	bc := gray[yp * w + x]
	br := gray[yp * w + xp]
	gx := -tl + tr - 2.0 * ml + 2.0 * mr - bl + br
	gy := -tl - 2.0 * tc - tr + bl + 2.0 * bc + br
	return gx, gy
}

fn scharr_at(gray []f32, h int, w int, y int, x int) (f32, f32) {
	ym := core.clamp_i(y - 1, 0, h - 1)
	yp := core.clamp_i(y + 1, 0, h - 1)
	xm := core.clamp_i(x - 1, 0, w - 1)
	xp := core.clamp_i(x + 1, 0, w - 1)
	tl := gray[ym * w + xm]
	tc := gray[ym * w + x]
	tr := gray[ym * w + xp]
	ml := gray[y * w + xm]
	mr := gray[y * w + xp]
	bl := gray[yp * w + xm]
	bc := gray[yp * w + x]
	br := gray[yp * w + xp]
	gx := -3.0 * tl + 3.0 * tr - 10.0 * ml + 10.0 * mr - 3.0 * bl + 3.0 * br
	gy := -3.0 * tl - 10.0 * tc - 3.0 * tr + 3.0 * bl + 10.0 * bc + 3.0 * br
	return gx, gy
}

fn gauss3x3_at(gray []f32, h int, w int, y int, x int) f32 {
	ym := core.clamp_i(y - 1, 0, h - 1)
	yp := core.clamp_i(y + 1, 0, h - 1)
	xm := core.clamp_i(x - 1, 0, w - 1)
	xp := core.clamp_i(x + 1, 0, w - 1)
	sum := gray[ym * w + xm] + 2.0 * gray[ym * w + x] + gray[ym * w + xp] +
		2.0 * gray[y * w + xm] + 4.0 * gray[y * w + x] + 2.0 * gray[y * w + xp] +
		gray[yp * w + xm] + 2.0 * gray[yp * w + x] + gray[yp * w + xp]
	return sum / 16.0
}

const gauss5_weights = [f32(1.0), 4.0, 6.0, 4.0, 1.0]!

fn gauss5x5_at(gray []f32, h int, w int, y int, x int) f32 {
	mut sum := f32(0.0)
	for dy in -2 .. 3 {
		yy := core.clamp_i(y + dy, 0, h - 1)
		wy := gauss5_weights[dy + 2]
		row := yy * w
		for dx in -2 .. 3 {
			xx := core.clamp_i(x + dx, 0, w - 1)
			sum += wy * gauss5_weights[dx + 2] * gray[row + xx]
		}
	}
	return sum / 256.0
}

fn gray_to_rgb(gray []u8) []u8 {
	mut out := []u8{len: gray.len * 3}
	for i, v in gray {
		base := i * 3
		out[base] = v
		out[base + 1] = v
		out[base + 2] = v
	}
	return out
}

fn preproc_scribble_cpu(rgb []u8, h int, w int, invert bool, dilate_radius int, threshold u8) []u8 {
	gray := build_gray_plane(rgb, h, w)
	mut bin := []u8{len: h * w}
	thr_f := f32(threshold)
	for y in 0 .. h {
		for x in 0 .. w {
			gx, gy := sobel_at(gray, h, w, y, x)
			mag := f32(math.sqrt(f64(gx * gx + gy * gy)))
			bin[y * w + x] = if mag >= thr_f { u8(255) } else { u8(0) }
		}
	}
	mut out_g := []u8{len: h * w}
	if dilate_radius <= 0 {
		for i in 0 .. h * w {
			out_g[i] = if invert { u8(255 - bin[i]) } else { bin[i] }
		}
		return gray_to_rgb(out_g)
	}
	// Reuse O(W*H) separable monotonic-deque dilation from image_mask.v.
	dilated := imaging.mask_morph_separable(bin, w, h, dilate_radius, true)
	for i in 0 .. h * w {
		out_g[i] = if invert { u8(255 - dilated[i]) } else { dilated[i] }
	}
	return gray_to_rgb(out_g)
}

fn preproc_softedge_cpu(rgb []u8, h int, w int, gain f32, lineart bool) []u8 {
	gray := build_gray_plane(rgb, h, w)
	mut out_g := []u8{len: h * w}
	for y in 0 .. h {
		for x in 0 .. w {
			val := if lineart {
				g3 := gauss3x3_at(gray, h, w, y, x)
				g5 := gauss5x5_at(gray, h, w, y, x)
				f32(math.abs(f64(g3 - g5))) * gain
			} else {
				gx, gy := scharr_at(gray, h, w, y, x)
				f32(math.sqrt(f64(gx * gx + gy * gy))) / 16.0 * gain
			}
			out_g[y * w + x] = clamp_u8_f32(val)
		}
	}
	return gray_to_rgb(out_g)
}

fn preproc_tile_cpu(rgb []u8, h int, w int, blur_radius int) []u8 {
	if blur_radius <= 0 {
		return rgb.clone()
	}
	win := 2 * blur_radius + 1
	inv_win := f32(1.0) / f32(win)
	mut horiz := []f32{len: h * w * 3}
	for y in 0 .. h {
		row := y * w
		for c in 0 .. 3 {
			mut sum := 0
			for k in -blur_radius .. blur_radius + 1 {
				xx := core.clamp_i(k, 0, w - 1)
				sum += int(rgb[(row + xx) * 3 + c])
			}
			for x in 0 .. w {
				horiz[(row + x) * 3 + c] = f32(sum) * inv_win
				sub_x := core.clamp_i(x - blur_radius, 0, w - 1)
				add_x := core.clamp_i(x + blur_radius + 1, 0, w - 1)
				sum += int(rgb[(row + add_x) * 3 + c]) - int(rgb[(row + sub_x) * 3 + c])
			}
		}
	}
	mut out := []u8{len: h * w * 3}
	tile_x := 32
	for xb := 0; xb < w; xb += tile_x {
		x_end := if xb + tile_x < w { xb + tile_x } else { w }
		for x in xb .. x_end {
			for c in 0 .. 3 {
				mut sum := f32(0.0)
				for k in -blur_radius .. blur_radius + 1 {
					yy := core.clamp_i(k, 0, h - 1)
					sum += horiz[(yy * w + x) * 3 + c]
				}
				for y in 0 .. h {
					out[(y * w + x) * 3 + c] = clamp_u8_f32(sum * inv_win)
					sub_y := core.clamp_i(y - blur_radius, 0, h - 1)
					add_y := core.clamp_i(y + blur_radius + 1, 0, h - 1)
					sum += horiz[(add_y * w + x) * 3 + c] - horiz[(sub_y * w + x) * 3 + c]
				}
			}
		}
	}
	return out
}

fn otsu_canny_thresholds(mag []f32) (f32, f32) {
	mut max_mag := f32(0.0)
	for v in mag {
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) || v <= 0.0 {
			continue
		}
		if v > max_mag {
			max_mag = v
		}
	}
	if max_mag <= 1e-6 {
		return f32(0.0), f32(0.0)
	}
	// Exclude zero-dominant NMS background so Otsu separates weak noise edges from strong ridges.
	mut hist := [256]f64{}
	scale := 255.0 / f64(max_mag)
	for v in mag {
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) || v <= 0.0 {
			continue
		}
		mut bin := int(math.max(0.0, math.min(255.0, math.floor(f64(v) * scale + 0.5))))
		if bin > 255 {
			bin = 255
		}
		hist[bin] += 1.0
	}
	mut total := 0.0
	mut sum_all := 0.0
	for i := 0; i < 256; i++ {
		total += hist[i]
		sum_all += f64(i) * hist[i]
	}
	if total <= 0.0 {
		return f32(0.0), f32(0.0)
	}
	mut w_bg := 0.0
	mut sum_bg := 0.0
	mut best_var := -1.0
	mut best_bin := 0
	for i := 0; i < 256; i++ {
		w_bg += hist[i]
		if w_bg <= 0.0 {
			continue
		}
		w_fg := total - w_bg
		if w_fg <= 0.0 {
			break
		}
		sum_bg += f64(i) * hist[i]
		mu_bg := sum_bg / w_bg
		mu_fg := (sum_all - sum_bg) / w_fg
		diff := mu_bg - mu_fg
		between := w_bg * w_fg * diff * diff
		if between > best_var {
			best_var = between
			best_bin = i
		}
	}
	// Unimodal positive ridge (e.g., crisp binary step edge): pick half-max so edges are kept.
	high := if best_var <= 0.0 {
		f32(0.5) * max_mag
	} else {
		f32(math.min(f64(max_mag), (f64(best_bin) + 1.0) / 255.0 * f64(max_mag)))
	}
	return f32(0.5) * high, high
}

fn preproc_canny_cpu(rgb []u8, h int, w int, low_thresh f32, high_thresh f32) []u8 {
	raw := build_gray_plane(rgb, h, w)
	mut blur := []f32{len: h * w}
	for y in 0 .. h {
		for x in 0 .. w {
			blur[y * w + x] = gauss5x5_at(raw, h, w, y, x) / 255.0
		}
	}
	mut mag := []f32{len: h * w}
	mut dir := []u8{len: h * w}
	for y in 0 .. h {
		for x in 0 .. w {
			gx, gy := sobel_at(blur, h, w, y, x)
			mag[y * w + x] = f32(math.sqrt(f64(gx * gx + gy * gy)))
			// Match preproc.cu octant NMS constants and tie-break operators exactly.
			ax := f32(math.abs(f64(gx)))
			ay := f32(math.abs(f64(gy)))
			tan22 := f32(0.4142135623730950488)
			tan67 := f32(2.4142135623730950488)
			same_sign := ((gx > 0.0) == (gy > 0.0)) || gx == 0.0 || gy == 0.0
			if ax == 0.0 && ay == 0.0 {
				dir[y * w + x] = 0
			} else if same_sign {
				if ay >= tan67 * ax {
					dir[y * w + x] = 2
				} else if ay >= tan22 * ax {
					dir[y * w + x] = 1
				} else {
					dir[y * w + x] = 0
				}
			} else {
				if ay > tan67 * ax {
					dir[y * w + x] = 2
				} else if ay > tan22 * ax {
					dir[y * w + x] = 3
				} else {
					dir[y * w + x] = 0
				}
			}
		}
	}
	mut nms := []f32{len: h * w}
	for y in 1 .. h - 1 {
		for x in 1 .. w - 1 {
			m := mag[y * w + x]
			mut m1 := f32(0.0)
			mut m2 := f32(0.0)
			match dir[y * w + x] {
				0 {
					m1 = mag[y * w + (x - 1)]
					m2 = mag[y * w + (x + 1)]
				}
				1 {
					m1 = mag[(y - 1) * w + (x - 1)]
					m2 = mag[(y + 1) * w + (x + 1)]
				}
				2 {
					m1 = mag[(y - 1) * w + x]
					m2 = mag[(y + 1) * w + x]
				}
				else {
					m1 = mag[(y - 1) * w + (x + 1)]
					m2 = mag[(y + 1) * w + (x - 1)]
				}
			}
			if m >= m1 && m >= m2 {
				nms[y * w + x] = m
			}
		}
	}
	mut eff_low := low_thresh
	mut eff_high := high_thresh
	if eff_low == 0.0 && eff_high == 0.0 {
		eff_low, eff_high = otsu_canny_thresholds(nms)
		if eff_high <= 0.0 {
			return gray_to_rgb([]u8{len: h * w})
		}
	}
	mut edges := []u8{len: h * w}
	mut queue := []int{}
	for i in 0 .. h * w {
		if nms[i] >= eff_high {
			edges[i] = 255
			queue << i
		} else if nms[i] >= eff_low {
			edges[i] = 128
		}
	}
	mut head := 0
	for head < queue.len {
		idx := queue[head]
		head++
		cy := idx / w
		cx := idx % w
		for dy in -1 .. 2 {
			yy := cy + dy
			if yy < 0 || yy >= h {
				continue
			}
			for dx in -1 .. 2 {
				xx := cx + dx
				if xx < 0 || xx >= w {
					continue
				}
				ni := yy * w + xx
				if edges[ni] == 128 {
					edges[ni] = 255
					queue << ni
				}
			}
		}
	}
	for i in 0 .. h * w {
		if edges[i] != 255 {
			edges[i] = 0
		}
	}
	return gray_to_rgb(edges)
}

// NeuralPreprocPaths supplies optional safetensors checkpoint paths, configs, and
// external backbone features/masks for neural ControlNet preprocessors.
pub struct NeuralPreprocPaths {
pub:
	depth_path            string
	depth_cfg             &DepthVitConfig = unsafe { nil }
	normal_path           string
	normal_cfg            NormalHeadConfig
	normal_features       []f32
	pose_path             string
	pose_cfg              PoseNetConfig
	pose_peak_thresh      f32 = 0.1
	pose_paf_thresh       f32 = 0.05
	pose_min_valid        int = 3
	pose_min_score        f32 = 0.4
	pose_stick_radius     int = 4
	pose_joint_radius     int = 4
	line_seg_path         string
	line_seg_cfg          LineSegConfig
	line_seg_score_thresh f32 = 0.2
	seg_path              string
	seg_cfg               SegHeadConfig
	seg_features          [][]f32
	seg_heights           []int
	seg_widths            []int
	seg_mask              []int
}

fn rgb_u8_to_nchw_f32(rgb []u8, h int, w int, offset f32, scale f32) []f32 {
	hw := h * w
	mut nchw := []f32{len: 3 * hw}
	for i in 0 .. hw {
		base := i * 3
		nchw[i] = f32(rgb[base]) * scale + offset
		nchw[hw + i] = f32(rgb[base + 1]) * scale + offset
		nchw[2 * hw + i] = f32(rgb[base + 2]) * scale + offset
	}
	return nchw
}

// preprocess_rgb_cpu runs the pure-V CPU reference implementation for any PreprocessorKind.
pub fn preprocess_rgb_cpu(kind core.PreprocessorKind, rgb []u8, h int, w int, params &core.PreprocParams) ![]u8 {
	return preprocess_rgb_cpu_with_neural(kind, rgb, h, w, params, &NeuralPreprocPaths{})
}

// preprocess_rgb_cpu_with_neural dispatches CPU conditioning preprocessors, loading real
// neural weights when checkpoint paths are supplied in neural and falling back/erroring
// per the existing contract when absent.
pub fn preprocess_rgb_cpu_with_neural(kind core.PreprocessorKind, rgb []u8, h int, w int, params &core.PreprocParams, neural &NeuralPreprocPaths) ![]u8 {
	if h <= 0 || w <= 0 {
		return error('preprocess_rgb_cpu: invalid image dims ${w}x${h}')
	}
	expected := h * w * 3
	if rgb.len != expected {
		return error('preprocess_rgb_cpu: expected ${expected} RGB bytes, got ${rgb.len}')
	}
	if params.dilate_radius < 0 || params.dilate_radius > 16 || params.blur_radius < 0
		|| params.blur_radius > 16 {
		return error('preprocess_rgb_cpu: radii must be in [0, 16]')
	}
	return match kind {
		.none {
			rgb.clone()
		}
		.invert {
			mut out := []u8{len: expected}
			for i, v in rgb {
				out[i] = u8(255 - v)
			}
			out
		}
		.threshold {
			mut gray := []u8{len: h * w}
			for i in 0 .. h * w {
				gray[i] = if clamp_u8_f32(rgb_luma_f32(rgb, i * 3)) >= params.threshold {
					u8(255)
				} else {
					u8(0)
				}
			}
			gray_to_rgb(gray)
		}
		.scribble {
			preproc_scribble_cpu(rgb, h, w, params.invert, params.dilate_radius, params.threshold)
		}
		.sketch {
			preproc_scribble_cpu(rgb, h, w, true, params.dilate_radius, params.threshold)
		}
		.softedge {
			if !core.is_finite_f32(params.gain) || params.gain < 0.0 {
				return error('preprocess_rgb_cpu(softedge): invalid gain=${params.gain}')
			}
			preproc_softedge_cpu(rgb, h, w, params.gain, false)
		}
		.lineart {
			if !core.is_finite_f32(params.gain) || params.gain < 0.0 {
				return error('preprocess_rgb_cpu(lineart): invalid gain=${params.gain}')
			}
			preproc_softedge_cpu(rgb, h, w, params.gain, true)
		}
		.xdog {
			apply_xdog_rgb(rgb, w, h, params.xdog_sigma, params.xdog_k, params.xdog_p,
				params.xdog_epsilon, params.xdog_phi, params.invert)!
		}
		.tile {
			preproc_tile_cpu(rgb, h, w, params.blur_radius)
		}
		.canny {
			if !core.is_finite_f32(params.low_thresh) || !core.is_finite_f32(params.high_thresh)
				|| params.low_thresh < 0.0 || params.high_thresh < params.low_thresh {
				return error('preprocess_rgb_cpu(canny): invalid thresholds low=${params.low_thresh} high=${params.high_thresh}')
			}
			preproc_canny_cpu(rgb, h, w, params.low_thresh, params.high_thresh)
		}
		.mlsd {
			segs := if neural.line_seg_path.len > 0 {
				model := load_line_seg_weights(neural.line_seg_path, neural.line_seg_cfg)!
				nchw := rgb_u8_to_nchw_f32(rgb, h, w, 0.0, f32(1.0 / 255.0))
				score, disp, fh, fw := line_seg_head_forward(&model, nchw, h, w)!
				line_seg_decode_heatmap(score, disp, fh, fw, neural.line_seg_score_thresh,
					params.mlsd_min_len, f32(h) / f32(fh), f32(w) / f32(fw))!
			} else {
				detect_line_segments_grad(rgb, h, w, params.mlsd_grad_thresh,
					params.mlsd_min_len, params.mlsd_angle_tol)!
			}
			rasterize_line_segments(segs, h, w, [u8(255), u8(255), u8(255)]!)!
		}
		.normal {
			if neural.normal_path.len > 0 {
				model := load_normal_head_weights(neural.normal_path, neural.normal_cfg)!
				feat := if neural.normal_features.len > 0 {
					neural.normal_features
				} else if neural.normal_cfg.in_channels == 3 {
					rgb_u8_to_nchw_f32(rgb, h, w, 0.0, f32(1.0 / 255.0))
				} else if neural.normal_cfg.in_channels == 4 {
					hw := h * w
					mut f4 := []f32{len: 4 * hw}
					for i in 0 .. hw {
						base := i * 3
						f4[i] = f32(rgb[base]) / 255.0
						f4[hw + i] = f32(rgb[base + 1]) / 255.0
						f4[2 * hw + i] = f32(rgb[base + 2]) / 255.0
						f4[3 * hw + i] = rgb_luma_f32(rgb, base) / 255.0
					}
					f4
				} else {
					return error('preprocess_rgb_cpu(normal): normal_features required for in_channels=${neural.normal_cfg.in_channels}')
				}
				return normal_head_forward_rgb_with_convention(&model, feat, h, w,
					neural.normal_cfg.convention)!
			}
			if !params.normal_from_depth {
				return error('preprocess_rgb_cpu(normal): neural normal head safetensors weights not configured (normal.conv1/conv2/conv3 via load_normal_head_weights); set normal_from_depth=true when supplying a depth map')
			}
			mut depth := []f32{len: h * w}
			for i in 0 .. h * w {
				depth[i] = rgb_luma_f32(rgb, i * 3) / 255.0
			}
			op := if params.normal_sobel { NormalOperator.sobel } else { NormalOperator.scharr }
			depth_to_normal_rgb(depth, h, w, params.normal_strength, op)!
		}
		.depth {
			if neural.depth_path.len > 0 {
				if neural.depth_cfg == unsafe { nil } {
					return error('preprocess_rgb_cpu(depth): depth_cfg required when depth_path is set')
				}
				model := load_depth_weights(neural.depth_path, neural.depth_cfg)!
				return depth_preprocess_rgb(&model, rgb, h, w, params.invert)!
			}
			return error('preprocess_rgb_cpu(depth): neural depth ViT safetensors weights not configured (required by load_depth_weights)')
		}
		.openpose {
			if neural.pose_path.len > 0 {
				model := load_pose_net_weights(neural.pose_path, neural.pose_cfg)!
				nchw := rgb_u8_to_nchw_f32(rgb, h, w, -0.5, f32(1.0 / 255.0))
				hm, paf, fh, fw := pose_net_forward(&model, nchw, h, w)!
				peaks := pose_extract_peaks(hm, fh, fw, neural.pose_peak_thresh)!
				flat, persons := pose_associate_skeletons(peaks, paf, fh, fw,
					neural.pose_paf_thresh, neural.pose_min_valid, neural.pose_min_score)!
				return pose_rasterize_skeletons(flat, persons, h, w, f32(h) / f32(fh),
					f32(w) / f32(fw), neural.pose_stick_radius, neural.pose_joint_radius)!
			}
			return error('preprocess_rgb_cpu(openpose): neural pose net safetensors weights not configured (required by load_pose_net_weights)')
		}
		.seg {
			if neural.seg_mask.len > 0 {
				return seg_mask_to_rgb(neural.seg_mask, h, w)!
			}
			if neural.seg_path.len > 0 {
				model := load_seg_head_weights(neural.seg_path, neural.seg_cfg)!
				if neural.seg_features.len == 0 {
					return error('preprocess_rgb_cpu(seg): pyramid backbone features required for seg_head_forward')
				}
				logits, oh, ow := seg_head_forward(&model, neural.seg_features, neural.seg_heights,
					neural.seg_widths)!
				return seg_argmax_to_rgb(logits, model.cfg.num_classes, oh, ow)!
			}
			return error('preprocess_rgb_cpu(seg): neural segmentation head safetensors weights not configured (required by load_seg_head_weights)')
		}
	}
}

const wu_side = 33
const wu_grid = 32

struct WuBox {
mut:
	r0  int
	r1  int
	g0  int
	g1  int
	b0  int
	b1  int
	vol int
}

struct WuMoments {
mut:
	wt []i64
	mr []i64
	mg []i64
	mb []i64
	m2 []f64
}

@[inline]
fn wu_idx(r int, g int, b int) int {
	return (r * wu_side + g) * wu_side + b
}

fn wu_box_sum_i64(tbl []i64, c WuBox) i64 {
	return tbl[wu_idx(c.r1, c.g1, c.b1)] - tbl[wu_idx(c.r1, c.g1, c.b0)]
		- tbl[wu_idx(c.r1, c.g0, c.b1)] + tbl[wu_idx(c.r1, c.g0, c.b0)]
		- tbl[wu_idx(c.r0, c.g1, c.b1)] + tbl[wu_idx(c.r0, c.g1, c.b0)]
		+ tbl[wu_idx(c.r0, c.g0, c.b1)] - tbl[wu_idx(c.r0, c.g0, c.b0)]
}

fn wu_box_sum_f64(tbl []f64, c WuBox) f64 {
	return tbl[wu_idx(c.r1, c.g1, c.b1)] - tbl[wu_idx(c.r1, c.g1, c.b0)]
		- tbl[wu_idx(c.r1, c.g0, c.b1)] + tbl[wu_idx(c.r1, c.g0, c.b0)]
		- tbl[wu_idx(c.r0, c.g1, c.b1)] + tbl[wu_idx(c.r0, c.g1, c.b0)]
		+ tbl[wu_idx(c.r0, c.g0, c.b1)] - tbl[wu_idx(c.r0, c.g0, c.b0)]
}

fn wu_face_sum_i64(tbl []i64, c WuBox, axis int, pos int) i64 {
	return match axis {
		0 {
			tbl[wu_idx(pos, c.g1, c.b1)] - tbl[wu_idx(pos, c.g1, c.b0)]
				- tbl[wu_idx(pos, c.g0, c.b1)] + tbl[wu_idx(pos, c.g0, c.b0)]
		}
		1 {
			tbl[wu_idx(c.r1, pos, c.b1)] - tbl[wu_idx(c.r1, pos, c.b0)]
				- tbl[wu_idx(c.r0, pos, c.b1)] + tbl[wu_idx(c.r0, pos, c.b0)]
		}
		else {
			tbl[wu_idx(c.r1, c.g1, pos)] - tbl[wu_idx(c.r1, c.g0, pos)]
				- tbl[wu_idx(c.r0, c.g1, pos)] + tbl[wu_idx(c.r0, c.g0, pos)]
		}
	}
}

fn wu_box_variance(m &WuMoments, c WuBox) f64 {
	wt := f64(wu_box_sum_i64(m.wt, c))
	if wt <= 0.0 {
		return 0.0
	}
	sr := f64(wu_box_sum_i64(m.mr, c))
	sg := f64(wu_box_sum_i64(m.mg, c))
	sb := f64(wu_box_sum_i64(m.mb, c))
	s2 := wu_box_sum_f64(m.m2, c)
	v := s2 - (sr * sr + sg * sg + sb * sb) / wt
	return if v > 0.0 { v } else { 0.0 }
}

fn wu_maximize_cut(m &WuMoments, c WuBox, axis int, whole_r f64, whole_g f64, whole_b f64, whole_w f64) (f64, int) {
	lo, hi := match axis {
		0 { c.r0, c.r1 }
		1 { c.g0, c.g1 }
		else { c.b0, c.b1 }
	}
	base_w := f64(wu_face_sum_i64(m.wt, c, axis, lo))
	base_r := f64(wu_face_sum_i64(m.mr, c, axis, lo))
	base_g := f64(wu_face_sum_i64(m.mg, c, axis, lo))
	base_b := f64(wu_face_sum_i64(m.mb, c, axis, lo))
	mut best := 0.0
	mut cut := -1
	for p := lo + 1; p < hi; p++ {
		hw := f64(wu_face_sum_i64(m.wt, c, axis, p)) - base_w
		if hw <= 0.0 {
			continue
		}
		rw := whole_w - hw
		if rw <= 0.0 {
			continue
		}
		hr := f64(wu_face_sum_i64(m.mr, c, axis, p)) - base_r
		hg := f64(wu_face_sum_i64(m.mg, c, axis, p)) - base_g
		hb := f64(wu_face_sum_i64(m.mb, c, axis, p)) - base_b
		rr := whole_r - hr
		rg := whole_g - hg
		rb := whole_b - hb
		score := (hr * hr + hg * hg + hb * hb) / hw + (rr * rr + rg * rg + rb * rb) / rw
		if score > best {
			best = score
			cut = p
		}
	}
	return best, cut
}

fn wu_split_box(m &WuMoments, box WuBox) (WuBox, WuBox, bool) {
	whole_w := f64(wu_box_sum_i64(m.wt, box))
	whole_r := f64(wu_box_sum_i64(m.mr, box))
	whole_g := f64(wu_box_sum_i64(m.mg, box))
	whole_b := f64(wu_box_sum_i64(m.mb, box))
	sr, cr := wu_maximize_cut(m, box, 0, whole_r, whole_g, whole_b, whole_w)
	sg, cg := wu_maximize_cut(m, box, 1, whole_r, whole_g, whole_b, whole_w)
	sb, cb := wu_maximize_cut(m, box, 2, whole_r, whole_g, whole_b, whole_w)
	mut axis := 0
	mut best := sr
	mut cut := cr
	if sg > best {
		axis = 1
		best = sg
		cut = cg
	}
	if sb > best {
		axis = 2
		cut = cb
	}
	if cut < 0 {
		return WuBox{ ...box, vol: 0 }, WuBox{}, false
	}
	mut a := box
	mut b := box
	if axis == 0 {
		a.r1 = cut
		b.r0 = cut
	} else if axis == 1 {
		a.g1 = cut
		b.g0 = cut
	} else {
		a.b1 = cut
		b.b0 = cut
	}
	a.vol = (a.r1 - a.r0) * (a.g1 - a.g0) * (a.b1 - a.b0)
	b.vol = (b.r1 - b.r0) * (b.g1 - b.g0) * (b.b1 - b.b0)
	return a, b, true
}

// build_inv_cmap_32 constructs an exact 32x32x32 Voronoi inverse colormap LUT for O(1) lookup.
fn build_inv_cmap_32(palette [][3]u8) []u8 {
	mut lut := []u8{len: wu_grid * wu_grid * wu_grid}
	for ri := 0; ri < wu_grid; ri++ {
		rc := ri * 8 + 4
		r_off := ri * wu_grid * wu_grid
		for gi := 0; gi < wu_grid; gi++ {
			gc := gi * 8 + 4
			g_off := r_off + gi * wu_grid
			for bi := 0; bi < wu_grid; bi++ {
				bc := bi * 8 + 4
				mut best_idx := 0
				mut best_d := 2_000_000_000
				for pi, col in palette {
					dr := rc - int(col[0])
					dg := gc - int(col[1])
					db := bc - int(col[2])
					d := dr * dr + dg * dg + db * db
					if d < best_d {
						best_d = d
						best_idx = pi
					}
				}
				lut[g_off + bi] = u8(best_idx)
			}
		}
	}
	return lut
}

// preprocess_palette_grid runs clean-room Xiaolin Wu 3D variance-minimizing RGB quantization
// with a 32x32x32 Voronoi inv_cmap LUT, yielding at most k_colors unique RGB colors (alpha preserved).
pub fn preprocess_palette_grid(px &core.DecodedPixels, k_colors int) !core.DecodedPixels {
	imaging.validate_postproc_img(px, 'preprocess_palette_grid')!
	if k_colors < 1 || k_colors > 256 {
		return error('preprocess_palette_grid: k_colors=${k_colors} out of bounds [1, 256]')
	}
	n_px := px.width * px.height
	ch := px.channels
	total_cells := wu_side * wu_side * wu_side
	mut m := WuMoments{
		wt: []i64{len: total_cells}
		mr: []i64{len: total_cells}
		mg: []i64{len: total_cells}
		mb: []i64{len: total_cells}
		m2: []f64{len: total_cells}
	}
	max_samples := 65536
	stride := if n_px > max_samples { (n_px + max_samples - 1) / max_samples } else { 1 }
	for i := 0; i < n_px; i += stride {
		base := i * ch
		r := int(px.pixels[base])
		g := int(px.pixels[base + 1])
		b := int(px.pixels[base + 2])
		idx := wu_idx((r >> 3) + 1, (g >> 3) + 1, (b >> 3) + 1)
		m.wt[idx]++
		m.mr[idx] += i64(r)
		m.mg[idx] += i64(g)
		m.mb[idx] += i64(b)
		m.m2[idx] += f64(r * r + g * g + b * b)
	}
	// 3D cumulative prefix moments along r, g, and b.
	for r := 1; r < wu_side; r++ {
		for g := 1; g < wu_side; g++ {
			mut aw := i64(0)
			mut ar := i64(0)
			mut ag := i64(0)
			mut ab := i64(0)
			mut a2 := 0.0
			for b := 1; b < wu_side; b++ {
				cur := wu_idx(r, g, b)
				prev_r := wu_idx(r - 1, g, b)
				prev_g := wu_idx(r, g - 1, b)
				prev_rg := wu_idx(r - 1, g - 1, b)
				aw += m.wt[cur]
				ar += m.mr[cur]
				ag += m.mg[cur]
				ab += m.mb[cur]
				a2 += m.m2[cur]
				m.wt[cur] = m.wt[prev_r] + m.wt[prev_g] - m.wt[prev_rg] + aw
				m.mr[cur] = m.mr[prev_r] + m.mr[prev_g] - m.mr[prev_rg] + ar
				m.mg[cur] = m.mg[prev_r] + m.mg[prev_g] - m.mg[prev_rg] + ag
				m.mb[cur] = m.mb[prev_r] + m.mb[prev_g] - m.mb[prev_rg] + ab
				m.m2[cur] = m.m2[prev_r] + m.m2[prev_g] - m.m2[prev_rg] + a2
			}
		}
	}
	mut boxes := []WuBox{cap: k_colors}
	mut vars := []f64{cap: k_colors}
	root := WuBox{
		r0:  0
		r1:  wu_grid
		g0:  0
		g1:  wu_grid
		b0:  0
		b1:  wu_grid
		vol: wu_grid * wu_grid * wu_grid
	}
	boxes << root
	vars << wu_box_variance(&m, root)
	for boxes.len < k_colors {
		mut best_idx := -1
		mut best_var := 0.0
		for i := 0; i < boxes.len; i++ {
			if boxes[i].vol > 1 && vars[i] > best_var {
				best_var = vars[i]
				best_idx = i
			}
		}
		if best_idx < 0 {
			break
		}
		left, right, ok := wu_split_box(&m, boxes[best_idx])
		if ok {
			boxes[best_idx] = left
			vars[best_idx] = if left.vol > 1 { wu_box_variance(&m, left) } else { 0.0 }
			c_var := if right.vol > 1 { wu_box_variance(&m, right) } else { 0.0 }
			boxes << right
			vars << c_var
		} else {
			boxes[best_idx] = left
			vars[best_idx] = 0.0
		}
	}
	mut palette := [][3]u8{cap: boxes.len}
	for c in boxes {
		wt := wu_box_sum_i64(m.wt, c)
		if wt <= 0 {
			continue
		}
		inv_w := 1.0 / f64(wt)
		palette << [
			clamp_u8_f32(f32(f64(wu_box_sum_i64(m.mr, c)) * inv_w)),
			clamp_u8_f32(f32(f64(wu_box_sum_i64(m.mg, c)) * inv_w)),
			clamp_u8_f32(f32(f64(wu_box_sum_i64(m.mb, c)) * inv_w)),
		]!
	}
	if palette.len == 0 {
		palette << [px.pixels[0], px.pixels[1], px.pixels[2]]!
	}
	inv_cmap := build_inv_cmap_32(palette)
	mut out := px.pixels.clone()
	for i := 0; i < n_px; i++ {
		base := i * ch
		cell := ((int(px.pixels[base]) >> 3) << 10) | ((int(px.pixels[base + 1]) >> 3) << 5) | (int(px.pixels[base + 2]) >> 3)
		chosen := palette[int(inv_cmap[cell])]
		out[base] = chosen[0]
		out[base + 1] = chosen[1]
		out[base + 2] = chosen[2]
	}
	return core.DecodedPixels{
		pixels:   out
		width:    px.width
		height:   px.height
		channels: ch
		mime:     px.mime
	}
}

fn patch_shuffle_rng_next(state u64) (u64, u64) {
	next_state := state + u64(0x9e3779b97f4a7c15)
	mut z := next_state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return next_state, z ^ (z >> 31)
}

// preprocess_patch_shuffle deterministically permutes non-overlapping patch_px x patch_px
// tiles using seed, preserving exact pixel histogram and total signal energy.
pub fn preprocess_patch_shuffle(px &core.DecodedPixels, patch_px int, seed u64) !core.DecodedPixels {
	imaging.validate_postproc_img(px, 'preprocess_patch_shuffle')!
	if patch_px < 1 || patch_px > 512 {
		return error('preprocess_patch_shuffle: patch_px=${patch_px} out of bounds [1, 512]')
	}
	cols := px.width / patch_px
	rows := px.height / patch_px
	n_patches := cols * rows
	if n_patches <= 1 {
		return core.DecodedPixels{
			pixels:   px.pixels.clone()
			width:    px.width
			height:   px.height
			channels: px.channels
			mime:     px.mime
		}
	}
	mut perm := []int{len: n_patches}
	for i := 0; i < n_patches; i++ {
		perm[i] = i
	}
	mut rng := seed
	for i := n_patches - 1; i > 0; i-- {
		next_rng, rval := patch_shuffle_rng_next(rng)
		rng = next_rng
		j := int(rval % u64(i + 1))
		tmp := perm[i]
		perm[i] = perm[j]
		perm[j] = tmp
	}
	w := px.width
	ch := px.channels
	mut out := px.pixels.clone()
	row_patch_bytes := patch_px * ch
	for dst_idx := 0; dst_idx < n_patches; dst_idx++ {
		src_idx := perm[dst_idx]
		dr := dst_idx / cols
		dc := dst_idx % cols
		sr := src_idx / cols
		sc := src_idx % cols
		for py := 0; py < patch_px; py++ {
			dst_off := ((dr * patch_px + py) * w + dc * patch_px) * ch
			src_off := ((sr * patch_px + py) * w + sc * patch_px) * ch
			for k := 0; k < row_patch_bytes; k++ {
				out[dst_off + k] = px.pixels[src_off + k]
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    px.width
		height:   px.height
		channels: ch
		mime:     px.mime
	}
}

fn build_gauss_kernel_1d(sigma f32) []f32 {
	mut radius := int(math.ceil(f64(3.0 * sigma)))
	if radius < 1 {
		radius = 1
	}
	len := 2 * radius + 1
	mut k := []f32{len: len}
	inv_2s2 := -0.5 / (f64(sigma) * f64(sigma))
	mut sum := f64(0.0)
	for i in -radius .. radius + 1 {
		w := math.exp(f64(i * i) * inv_2s2)
		k[i + radius] = f32(w)
		sum += w
	}
	if sum > 0.0 {
		inv := f32(1.0 / sum)
		for i in 0 .. len {
			k[i] *= inv
		}
	}
	return k
}

fn gaussian_blur_separable_f32(src []f32, w int, h int, sigma f32) []f32 {
	k := build_gauss_kernel_1d(sigma)
	radius := k.len / 2
	mut tmp := []f32{len: h * w}
	for y in 0 .. h {
		row := y * w
		for x in 0 .. w {
			mut sum := f32(0.0)
			for i in -radius .. radius + 1 {
				xx := core.clamp_i(x + i, 0, w - 1)
				sum += src[row + xx] * k[i + radius]
			}
			tmp[row + x] = sum
		}
	}
	mut dst := []f32{len: h * w}
	for y in 0 .. h {
		row := y * w
		for x in 0 .. w {
			mut sum := f32(0.0)
			for i in -radius .. radius + 1 {
				yy := core.clamp_i(y + i, 0, h - 1)
				sum += tmp[yy * w + x] * k[i + radius]
			}
			dst[row + x] = sum
		}
	}
	return dst
}

// apply_xdog_rgb computes an Extended Difference of Gaussians edge map on RGB8 HxWx3 data.
// Uses Rec. 709 luminance, separable Gaussian blurs (sigma and k*sigma, clamp-to-edge),
// and soft tanh thresholding. Outputs white strokes on black canvas by default.
fn apply_xdog_rgb(rgb []u8, w int, h int, sigma f32, k f32, p f32, epsilon f32, phi f32, invert bool) ![]u8 {
	if w <= 0 || h <= 0 {
		return error('apply_xdog_rgb: invalid image dims ${w}x${h}')
	}
	expected := i64(h) * i64(w) * 3
	if i64(rgb.len) != expected {
		return error('apply_xdog_rgb: expected ${expected} RGB bytes, got ${rgb.len}')
	}
	if !core.is_finite_f32(sigma) || sigma <= 0.0 {
		return error('apply_xdog_rgb: sigma must be finite and > 0, got ${sigma}')
	}
	if !core.is_finite_f32(k) || k <= 1.0 {
		return error('apply_xdog_rgb: k must be finite and > 1, got ${k}')
	}
	if !core.is_finite_f32(p) {
		return error('apply_xdog_rgb: p must be finite, got ${p}')
	}
	if !core.is_finite_f32(epsilon) {
		return error('apply_xdog_rgb: epsilon must be finite, got ${epsilon}')
	}
	if !core.is_finite_f32(phi) || phi <= 0.0 {
		return error('apply_xdog_rgb: phi must be finite and > 0, got ${phi}')
	}
	n := h * w
	mut luma := []f32{len: n}
	inv_255 := f32(1.0 / 255.0)
	for i in 0 .. n {
		base := i * 3
		luma[i] = (0.2126 * f32(rgb[base]) + 0.7152 * f32(rgb[base + 1]) +
			0.0722 * f32(rgb[base + 2])) * inv_255
	}
	g1 := gaussian_blur_separable_f32(luma, w, h, sigma)
	g2 := gaussian_blur_separable_f32(luma, w, h, k * sigma)
	mut out := []u8{len: n * 3}
	one_plus_p := f32(1.0) + p
	for i in 0 .. n {
		d := one_plus_p * g1[i] - p * g2[i]
		mut t := f32(1.0)
		if d < epsilon {
			raw := f32(1.0 + math.tanh(f64(phi * (d - epsilon))))
			t = if raw < 0.0 {
				f32(0.0)
			} else if raw > 1.0 {
				f32(1.0)
			} else {
				raw
			}
		}
		v := if invert { t } else { f32(1.0) - t }
		b := clamp_u8_f32(v * 255.0)
		base := i * 3
		out[base] = b
		out[base + 1] = b
		out[base + 2] = b
	}
	return out
}
