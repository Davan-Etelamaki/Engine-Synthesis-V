// Extracted image-ops dispatch for xform.*, comp.*, clean.*, and mask.* operations,
// keeping image_ops_exec.v below the formatted 1500-LOC monolith ceiling and wiring
// classical workflow filters, geodesic mask feathering, preview PNG, and zone layout.
module diffusion

import math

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
		out[i] = mask_clamp_u8_f32(out_f[i] * f32(255.0))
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
