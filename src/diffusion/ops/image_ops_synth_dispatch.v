// Extracted image-ops dispatch for xform.*, comp.*, clean.*, and mask.* operations,
// keeping image_ops_exec.v below the formatted 1500-LOC monolith ceiling and wiring
// classical workflow filters, geodesic mask feathering, preview PNG, and zone layout.
module ops

import math
import diffusion.core
import diffusion.imaging

fn exec_synth_comp_op(op_name string, item &ImageOpItem, cur_rgba []u8, cur_sel []u8, mask []u8, cur_w int, cur_h int) !([]u8, []u8) {
	mode := item.mode.trim_space().to_lower()
	if op_name == 'comp.refine_mask' && mode.len > 0 && mode !in ['guided', 'grabcut', 'geodesic'] {
		return error('unsupported comp.refine_mask mode: ${item.mode}')
	}
	if op_name == 'comp.refine_mask' && mode == 'grabcut' {
		if mask.len != cur_w * cur_h {
			return error('comp.refine_mask grabcut requires active selection mask')
		}
		refined := grabcut_refine_mask(cur_rgba, mask, cur_w, cur_h, param_int(item.params, 'iters', 3))!
		return cur_rgba, refined
	}
	if op_name == 'comp.refine_mask' && mode == 'geodesic' {
		refined := exec_geodesic_mask_op(item, cur_rgba, mask, cur_w, cur_h)!
		return cur_rgba, refined
	}
	comp_out := dispatch_compositing_op(op_name, item, cur_rgba, mask, cur_w, cur_h)!
	if op_name == 'comp.refine_mask' {
		n_px := cur_w * cur_h
		mut refined_sel := []u8{len: n_px}
		for i := 0; i < n_px; i++ {
			refined_sel[i] = comp_out[i * 4]
		}
		return cur_rgba, refined_sel
	}
	return comp_out, cur_sel
}

fn exec_geodesic_mask_op(item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	n_px := w * h
	if mask.len != n_px {
		return error('mask.geodesic_feather requires active selection mask (${n_px} bytes)')
	}
	mut mask_f := []f32{len: n_px}
	mut guide_rgb := []u8{len: n_px * 3}
	for i := 0; i < n_px; i++ {
		mask_f[i] = f32(mask[i]) / f32(255.0)
		guide_rgb[i * 3] = rgba[i * 4]
		guide_rgb[i * 3 + 1] = rgba[i * 4 + 1]
		guide_rgb[i * 3 + 2] = rgba[i * 4 + 2]
	}
	expand_px := param_int(item.params, 'expand_px', 0)
	feather_px := param_f32(item.params, 'feather_px', param_f32(item.params, 'radius', 6.0))
	edge_wt := param_f32(item.params, 'edge_weight', 4.0)
	out_f := prepare_workflow_geodesic_mask(mask_f, guide_rgb, w, h, expand_px, feather_px, edge_wt)!
	mut out := []u8{len: n_px}
	for i := 0; i < n_px; i++ {
		out[i] = imaging.mask_clamp_u8_f32(out_f[i] * f32(255.0))
	}
	return out
}

fn exec_clean_filter_or_synth_op(op_name string, item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	match op_name {
		'clean.kuwahara', 'clean.median', 'clean.morph' {
			kind := match op_name {
				'clean.kuwahara' {
					WorkflowFilterKind.kuwahara
				}
				'clean.median' {
					WorkflowFilterKind.median
				}
				else {
					mmode := item.mode.trim_space().to_lower()
					match mmode {
						'erode' { WorkflowFilterKind.erode }
						'dilate' { WorkflowFilterKind.dilate }
						'', 'open' { WorkflowFilterKind.open }
						'close' { WorkflowFilterKind.close }
						'gaussian', 'lindeberg' { WorkflowFilterKind.lindeberg_gaussian }
						'box' { WorkflowFilterKind.box_blur_3pass }
						else { return error('unsupported clean.morph mode: ${item.mode}') }
					}
				}
			}
			radius := param_int(item.params, 'radius', 2)
			sigma := param_f64(item.params, 'sigma', 1.5)
			mut filtered := apply_workflow_image_filter_u8(rgba, w, h, 4, kind, radius, sigma)!
			for i := 0; i < w * h; i++ {
				filtered[i * 4 + 3] = rgba[i * 4 + 3]
			}
			return blend_comp_with_mask(rgba, filtered, mask, w, h, 4)
		}
		'clean.preview_png' {
			max_side := param_int(item.params, 'max_side', 256)
			png_bytes := build_workflow_preview_png(rgba, w, h, max_side)!
			if png_bytes.len < 8 {
				return error('clean.preview_png produced truncated PNG output')
			}
			return rgba.clone()
		}
		else {
			return exec_clean_synth_op(op_name, item, rgba, mask, w, h)
		}
	}
}

fn exec_synth_xform_op(op_name string, item &ImageOpItem, cur_rgba []u8, cur_sel []u8, cur_w int, cur_h int) !([]u8, []u8, int, int) {
	match op_name {
		'xform.mesh_warp' {
			out_rgba, out_sel := exec_mesh_warp_op(item, cur_rgba, cur_sel, cur_w, cur_h)!
			return out_rgba, out_sel, cur_w, cur_h
		}
		'xform.layout_crop' {
			bw := param_f64(item.params, 'w', f64(cur_w) * 0.5)
			bh := param_f64(item.params, 'h', f64(cur_h) * 0.5)
			margin := param_f64(item.params, 'margin', 4.0)
			boxes := [
				LayoutBox{
					id: 'zone_0'
					x:  param_f64(item.params, 'x', margin)
					y:  param_f64(item.params, 'y', margin)
					w:  bw
					h:  bh
				},
			]
			constraints := [
				LayoutConstraint{
					kind:   .margin_left
					a:      0
					target: margin
				},
				LayoutConstraint{
					kind:   .margin_top
					a:      0
					target: margin
				},
			]
			solved := resolve_workflow_zone_layout(boxes, constraints, f64(cur_w), f64(cur_h))!
			sb := solved.boxes[0]
			crop_p := {
				'x':      math.round(sb.x)
				'y':      math.round(sb.y)
				'w':      math.round(sb.w)
				'h':      math.round(sb.h)
				'pixels': 1.0
			}
			return crop_rgba_and_sel(cur_rgba, cur_sel, cur_w, cur_h, crop_p)
		}
		'xform.crop' {
			return crop_rgba_and_sel(cur_rgba, cur_sel, cur_w, cur_h, item.params)
		}
		'xform.basic' {
			params := apply_xform_basic_mode(item.params, item.mode)!
			inv_h := build_affine_inv_h(params, cur_w, cur_h)!
			out_rgba := run_warp_kernel(cur_rgba, cur_w, cur_h, 0, inv_h, []f32{})!
			mut out_sel := cur_sel.clone()
			if cur_sel.len == cur_w * cur_h && has_nonzero_mask(cur_sel) {
				out_sel = warp_mask_u8(cur_sel, cur_w, cur_h, 0, inv_h, []f32{})!
			}
			return out_rgba, out_sel, cur_w, cur_h
		}
		'xform.perspective' {
			inv_h := solve_perspective_inv_h(item.points, cur_w, cur_h)!
			out_rgba := run_warp_kernel(cur_rgba, cur_w, cur_h, 0, inv_h, []f32{})!
			mut out_sel := cur_sel.clone()
			if cur_sel.len == cur_w * cur_h && has_nonzero_mask(cur_sel) {
				out_sel = warp_mask_u8(cur_sel, cur_w, cur_h, 0, inv_h, []f32{})!
			}
			return out_rgba, out_sel, cur_w, cur_h
		}
		'xform.liquify' {
			lmode := item.mode.trim_space().to_lower()
			mut use_field := lmode in ['reconstruct', 'field', 'twirl_ccw']
				|| param_f64(item.params, 'field', 0.0) != 0.0
			if !use_field && item.strokes.len >= 7 && item.strokes.len % 7 == 0 {
				for si := 0; si < item.strokes.len; si += 7 {
					if int(math.round(f64(item.strokes[si]))) >= 4 {
						use_field = true
						break
					}
				}
			}
			if use_field {
				out_rgba, out_sel := exec_liquify_field_op(item, cur_rgba, cur_sel, cur_w, cur_h)!
				return out_rgba, out_sel, cur_w, cur_h
			}
			mut strokes := item.strokes.clone()
			if strokes.len == 0 {
				kind := match lmode {
					'', 'push' { f32(0.0) }
					'bloat' { f32(1.0) }
					'pinch' { f32(2.0) }
					'swirl', 'twirl' { f32(3.0) }
					else { return error('unsupported xform.liquify mode: ${item.mode}') }
				}
				min_dim := math.min(cur_w, cur_h)
				mut r_norm := param_f32(item.params, 'radius', 0.15)
				if r_norm > 1.0 && min_dim > 0 {
					r_norm = r_norm / f32(min_dim)
				}
				r_norm = clamp_f32(r_norm, 0.03, 0.6)
				rad := clamp_f32(r_norm * f32(min_dim), 1.0, f32(max_image_ops_dim))
				strokes = [kind, param_f32(item.params, 'cx', 0.5) * f32(cur_w),
					param_f32(item.params, 'cy', 0.5) * f32(cur_h),
					param_f32(item.params, 'dx', 0.05) * f32(cur_w),
					param_f32(item.params, 'dy', 0.0) * f32(cur_h), rad,
					clamp_f32(param_f32(item.params, 'strength', 0.5), -2.0, 2.0)]
			}
			if strokes.len % 7 != 0 {
				return error('xform.liquify strokes must be multiples of 7 floats')
			}
			out_rgba := run_warp_kernel(cur_rgba, cur_w, cur_h, 1, [9]f32{}, strokes)!
			mut out_sel := cur_sel.clone()
			if cur_sel.len == cur_w * cur_h && has_nonzero_mask(cur_sel) {
				out_sel = warp_mask_u8(cur_sel, cur_w, cur_h, 1, [9]f32{}, strokes)!
			}
			return out_rgba, out_sel, cur_w, cur_h
		}
		else {
			return error('unknown image op: ${item.op}')
		}
	}
}

// WorkflowFilterKind selects a classical deterministic image filter for workflow post/pre-processing.
pub enum WorkflowFilterKind {
	erode
	dilate
	open
	close
	median
	kuwahara
	lindeberg_gaussian
	box_blur_3pass
}

// apply_workflow_image_filter_u8 runs a deterministic classical image filter over an 8-bit image
// (van Herk morphology, Huang sliding-histogram median, integral-image Kuwahara, Lindeberg
// exact discrete Gaussian, or 3-pass box blur).
pub fn apply_workflow_image_filter_u8(pixels []u8, width int, height int, channels int, kind WorkflowFilterKind, radius int, sigma f64) ![]u8 {
	validate_u8_image_dims(pixels, width, height, channels)!
	match kind {
		.erode {
			return morph_erode_u8(pixels, width, height, channels, radius)
		}
		.dilate {
			return morph_dilate_u8(pixels, width, height, channels, radius)
		}
		.open {
			return morph_open_u8(pixels, width, height, channels, radius)
		}
		.close {
			return morph_close_u8(pixels, width, height, channels, radius)
		}
		.median {
			return huang_median_filter_u8(pixels, width, height, channels, radius)
		}
		.kuwahara {
			return kuwahara_filter_u8(pixels, width, height, channels, radius)
		}
		.lindeberg_gaussian, .box_blur_3pass {
			mut fbuf := []f32{len: pixels.len}
			for i, b in pixels {
				fbuf[i] = f32(b) / 255.0
			}
			blurred := if kind == .lindeberg_gaussian {
				lindeberg_gaussian_blur_f32(fbuf, width, height, channels, sigma)!
			} else {
				box_blur_3pass_f32(fbuf, width, height, channels, sigma)!
			}
			mut out := []u8{len: blurred.len}
			for i, v in blurred {
				scaled := int(v * 255.0 + 0.5)
				out[i] = u8(core.clamp_i(scaled, 0, 255))
			}
			return out
		}
	}
}

// build_workflow_preview_png downscales an RGBA8 workflow output using premultiplied-alpha
// exact integer area downscaling (when exceeding max_side) and encodes it via the L1-streaming
// 2-row PNG encoder.
pub fn build_workflow_preview_png(rgba []u8, src_w int, src_h int, max_side int) ![]u8 {
	validate_u8_image_dims(rgba, src_w, src_h, 4)!
	if max_side <= 0 {
		return error('max_side must be > 0, got ${max_side}')
	}
	mut dst_w := src_w
	mut dst_h := src_h
	if src_w > max_side || src_h > max_side {
		if src_w >= src_h {
			dst_w = max_side
			dst_h = core.clamp_i((src_h * max_side + src_w / 2) / src_w, 1, max_side)
		} else {
			dst_h = max_side
			dst_w = core.clamp_i((src_w * max_side + src_h / 2) / src_h, 1, max_side)
		}
	}
	scaled := if dst_w != src_w || dst_h != src_h {
		downscale_area_premul_rgba(rgba, src_w, src_h, dst_w, dst_h)!
	} else {
		rgba
	}
	return encode_png_streaming_2row(scaled, dst_w, dst_h, 4)
}

// prepare_workflow_geodesic_mask applies optional van Herk morphological expansion/contraction
// followed by gradient-weighted geodesic edge-aware feathering for workflow inpainting masks.
pub fn prepare_workflow_geodesic_mask(mask []f32, guide_rgb []u8, width int, height int, expand_px int, feather_px f32, edge_weight f32) ![]f32 {
	if width <= 0 || height <= 0 {
		return error('mask dimensions must be positive, got ${width}x${height}')
	}
	n := width * height
	if mask.len != n {
		return error('mask length mismatch: got ${mask.len}, expected ${n}')
	}
	mut cur_mask := mask.clone()
	if expand_px > 0 {
		expanded := geodesic_feather_mask(cur_mask, guide_rgb, width, height, f32(expand_px) + f32(1e-3),
			edge_weight)!
		for i in 0 .. n {
			if expanded[i] > f32(1e-4) {
				cur_mask[i] = 1.0
			}
		}
	} else if expand_px < 0 {
		mut mask_u8 := []u8{len: n}
		for i in 0 .. n {
			v := int(cur_mask[i] * 255.0 + 0.5)
			mask_u8[i] = u8(core.clamp_i(v, 0, 255))
		}
		morphed := morph_erode_u8(mask_u8, width, height, 1, -expand_px)!
		for i in 0 .. n {
			cur_mask[i] = f32(morphed[i]) / 255.0
		}
	}
	return geodesic_feather_mask(cur_mask, guide_rgb, width, height, feather_px, edge_weight)
}

// resolve_workflow_zone_layout solves multi-layer 2D layout constraints for regional
// workflow composition via damped Levenberg-Marquardt with DOF & conflict reporting.
pub fn resolve_workflow_zone_layout(boxes []LayoutBox, constraints []LayoutConstraint, canvas_w f64, canvas_h f64) !LayoutSolveResult {
	return solve_layout_lm(boxes, constraints, canvas_w, canvas_h, 64)
}
