// Single canonical schema table for all stateful image editor and server pixel ops.
// Shared by /v1/image/ops route validation, AI Edit editor_ops allowlist, and contract tests.
module ops

import diffusion.core
import math
import x.json2

pub const image_ops_max_ops = 64

pub struct ImageOpSchemaSpec {
pub:
	op               string
	family           string
	modes            []string
	numeric_params   []string
	top_level_fields []string
	server_exec      bool
	client_only      bool
	summary          string
}

pub fn canonical_image_op_schemas() []ImageOpSchemaSpec {
	return [
		// Tone family (server GPU/SIMD executable)
		ImageOpSchemaSpec{
			op: 'tone.levels', family: 'tone'
			numeric_params: ['in_black', 'in_white', 'gamma', 'out_black', 'out_white']
			server_exec: true
			summary: 'Input/output levels and gamma curve adjustment.'
		},
		ImageOpSchemaSpec{
			op: 'tone.curves', family: 'tone'
			top_level_fields: ['points', 'curve_r', 'curve_g', 'curve_b']
			server_exec: true
			summary: 'Master and per-channel monotone cubic spline curves.'
		},
		ImageOpSchemaSpec{
			op: 'tone.balance', family: 'tone'
			numeric_params: ['exposure', 'brightness', 'contrast', 'shadows_r', 'shadows_g',
				'shadows_b', 'midtones_r', 'midtones_g', 'midtones_b', 'highlights_r',
				'highlights_g', 'highlights_b']
			server_exec: true
			summary: 'Exposure, contrast, and 3-way RGB color balance.'
		},
		ImageOpSchemaSpec{
			op: 'tone.white_balance', family: 'tone'
			numeric_params: ['temp', 'temperature', 'tint']
			server_exec: true
			summary: 'Color temperature and green-magenta tint shift.'
		},
		ImageOpSchemaSpec{
			op: 'tone.hsl', family: 'tone'
			numeric_params: ['vibrance', 'saturation', 'hue', 'lightness']
			server_exec: true
			summary: 'Hue, saturation, vibrance, and lightness grading.'
		},
		ImageOpSchemaSpec{
			op: 'tone.shadow_highlight', family: 'tone'
			numeric_params: ['shadows', 'highlights']
			server_exec: true
			summary: 'Shadow lift and highlight recovery.'
		},
		ImageOpSchemaSpec{
			op: 'tone.colorize', family: 'tone'
			numeric_params: ['hue', 'saturation', 'lightness']
			server_exec: true
			summary: 'Monochrome hue/saturation colorization.'
		},
		ImageOpSchemaSpec{
			op: 'tone.gradient_map', family: 'tone'
			top_level_fields: ['color', 'color2', 'stops']
			server_exec: true
			summary: 'Map luminance through a color gradient LUT.'
		},
		ImageOpSchemaSpec{
			op: 'tone.quantize', family: 'tone'
			numeric_params: ['levels']
			server_exec: true
			summary: 'Posterize channel levels.'
		},
		ImageOpSchemaSpec{
			op: 'tone.desaturate', family: 'tone'
			modes: ['luma', 'luminance', 'average', 'avg', 'lightness']
			server_exec: true
			summary: 'Convert pixels to grayscale.'
		},
		ImageOpSchemaSpec{
			op: 'tone.auto_balance', family: 'tone'
			server_exec: true
			summary: 'Percentile-based automatic contrast stretch.'
		},
		ImageOpSchemaSpec{
			op: 'tone.scan_cleanup', family: 'tone'
			modes: ['luma', 'color', 'luminance', 'ink', 'bw', 'grayscale', 'gray', 'average',
				'avg', 'lightness']
			numeric_params: ['blur_radius', 'radius', 'black_point', 'in_black', 'white_point',
				'in_white', 'gamma']
			server_exec: true
			summary: 'Flatten paper lighting and clean scan background (luma/color preserves colored strokes; ink/bw/grayscale outputs monochrome line art).'
		},
		// FX & Style family
		ImageOpSchemaSpec{
			op: 'fx.sharpen', family: 'fx'
			numeric_params: ['radius', 'amount', 'threshold']
			server_exec: true
			summary: 'Unsharp mask sharpening.'
		},
		ImageOpSchemaSpec{
			op: 'fx.blur', family: 'fx'
			modes: ['gaussian', 'motion', 'surface', 'bilateral']
			numeric_params: ['radius', 'threshold', 'angle_deg', 'angle']
			server_exec: true
			summary: 'Gaussian, motion, or edge-preserving surface blur.'
		},
		ImageOpSchemaSpec{
			op: 'fx.vignette', family: 'fx'
			numeric_params: ['amount', 'midpoint', 'feather']
			top_level_fields: ['color2']
			server_exec: true
			summary: 'Radial edge darkening or tint vignette.'
		},
		ImageOpSchemaSpec{
			op: 'fx.grain', family: 'fx'
			numeric_params: ['amount', 'monochrome', 'seed']
			server_exec: true
			summary: 'Deterministic film grain noise.'
		},
		ImageOpSchemaSpec{
			op: 'fx.pixelate', family: 'fx'
			numeric_params: ['cell_size', 'size']
			server_exec: true
			summary: 'Mosaic block pixelation.'
		},
		ImageOpSchemaSpec{
			op: 'style.set', family: 'style'
			modes: ['drop_shadow', 'outer_glow', 'stroke']
			numeric_params: ['offset_x', 'offset_y', 'radius', 'size', 'opacity']
			top_level_fields: ['color']
			server_exec: true
			summary: 'Apply drop shadow, outer glow, or stroke layer style.'
		},
		ImageOpSchemaSpec{
			op: 'style.clear', family: 'style'
			client_only: true
			summary: 'Clear active layer styles on the client stack.'
		},
		// Selection family (server GPU/SIMD executable)
		ImageOpSchemaSpec{
			op: 'sel.shape', family: 'sel'
			modes: ['rect', 'rectangle', 'ellipse', 'circle', 'lasso', 'polygon']
			numeric_params: ['x', 'y', 'w', 'width', 'h', 'height', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy',
				'rx', 'ry', 'r', 'feather']
			top_level_fields: ['points']
			server_exec: true
			summary: 'Create a rectangular, elliptical, or lasso selection mask.'
		},
		ImageOpSchemaSpec{
			op: 'sel.wand', family: 'sel'
			numeric_params: ['x', 'y', 'tolerance']
			top_level_fields: ['points', 'contiguous']
			server_exec: true
			summary: 'Color-tolerance flood-fill magic wand selection.'
		},
		ImageOpSchemaSpec{
			op: 'sel.color_range', family: 'sel'
			numeric_params: ['tolerance', 'fuzziness']
			top_level_fields: ['color', 'invert']
			server_exec: true
			summary: 'Select pixels matching a target RGB color range.'
		},
		ImageOpSchemaSpec{
			op: 'sel.subject', family: 'sel'
			modes: ['foreground', 'grabcut', 'sky']
			numeric_params: ['tolerance', 'feather']
			server_exec: true
			summary: 'Segment foreground subject into a selection mask.'
		},
		ImageOpSchemaSpec{
			op: 'sel.modify', family: 'sel'
			modes: ['all', 'none', 'clear', 'invert', 'grow', 'shrink', 'feather', 'border']
			numeric_params: ['radius', 'px']
			server_exec: true
			summary: 'Modify or clear the active selection mask.'
		},
		ImageOpSchemaSpec{
			op: 'sel.bool', family: 'sel'
			modes: ['union', 'add', 'subtract', 'sub', 'intersect', 'and']
			top_level_fields: ['mask_b_b64']
			server_exec: true
			summary: 'Combine current selection with mask_b via boolean op.'
		},
		// Transform family (server GPU/SIMD executable)
		ImageOpSchemaSpec{
			op: 'xform.crop', family: 'xform'
			numeric_params: ['x', 'y', 'w', 'width', 'h', 'height', 'normalized', 'pixel', 'pixels']
			server_exec: true
			summary: 'Crop canvas and selection to rectangle.'
		},
		ImageOpSchemaSpec{
			op: 'xform.layout_crop', family: 'xform'
			numeric_params: ['x', 'y', 'w', 'h', 'margin']
			server_exec: true
			summary: 'Resolve constrained zone layout and crop canvas and selection.'
		},
		ImageOpSchemaSpec{
			op: 'xform.basic', family: 'xform'
			modes: ['flip_h', 'horizontal', 'flip_v', 'vertical', 'rot_cw', 'rot90', 'cw',
				'rot_ccw', 'rot270', 'ccw', 'rot_180']
			numeric_params: ['scale', 'scale_x', 'scale_y', 'rotate_deg', 'flip_h', 'flip_v',
				'tx', 'ty', 'offset_x', 'offset_y', 'skew_x', 'skew_x_deg', 'skew_y', 'skew_y_deg']
			server_exec: true
			summary: 'Affine scale, rotate, flip, skew, and translate transform.'
		},
		ImageOpSchemaSpec{
			op: 'xform.perspective', family: 'xform'
			top_level_fields: ['points']
			server_exec: true
			summary: '4-corner homography perspective warp.'
		},
		ImageOpSchemaSpec{
			op: 'xform.liquify', family: 'xform'
			modes: ['push', 'bloat', 'pinch', 'swirl', 'twirl', 'reconstruct', 'field', 'twirl_ccw']
			numeric_params: ['cx', 'cy', 'dx', 'dy', 'radius', 'strength', 'pressure', 'density', 'field']
			top_level_fields: ['strokes']
			server_exec: true
			summary: 'Displacement-field liquify warp strokes.'
		},
		ImageOpSchemaSpec{
			op: 'xform.mesh_warp', family: 'xform'
			modes: ['none', 'identity', 'arc', 'bulge', 'flag', 'wave', 'fish', 'rise', 'inflate', 'twist']
			numeric_params: ['bend', 'subdiv']
			top_level_fields: ['points']
			server_exec: true
			summary: '4x4 bicubic Bezier patch mesh warp with anti-seam triangle overlap.'
		},
		// Cleanup / Inpainting family (server GPU/SIMD executable)
		ImageOpSchemaSpec{
			op: 'clean.content_aware_fill', family: 'clean'
			numeric_params: ['patch_size', 'patch', 'color_adapt']
			server_exec: true
			summary: 'Multi-scale PatchMatch content-aware hole fill with Gaussian EM voting.'
		},
		ImageOpSchemaSpec{
			op: 'clean.spot_heal', family: 'clean'
			numeric_params: ['radius', 'hardness']
			server_exec: true
			summary: 'Hierarchical push-pull spot healing with Jacobi smoothing and texture transfer.'
		},
		ImageOpSchemaSpec{
			op: 'clean.kuwahara', family: 'clean'
			numeric_params: ['radius']
			server_exec: true
			summary: 'Edge-preserving integral-image Kuwahara painterly smoothing filter.'
		},
		ImageOpSchemaSpec{
			op: 'clean.median', family: 'clean'
			numeric_params: ['radius']
			server_exec: true
			summary: 'Sliding-histogram median impulse-noise removal filter.'
		},
		ImageOpSchemaSpec{
			op: 'clean.morph', family: 'clean'
			modes: ['erode', 'dilate', 'open', 'close', 'gaussian', 'lindeberg', 'box']
			numeric_params: ['radius', 'sigma']
			server_exec: true
			summary: 'Morphological erode/dilate/open/close or discrete Gaussian/box filter.'
		},
		ImageOpSchemaSpec{
			op: 'clean.freq_heal', family: 'clean'
			numeric_params: ['src_x', 'src_y', 'dst_x', 'dst_y', 'radius', 'blur_radius', 'opacity']
			server_exec: true
			summary: 'Frequency-separated texture transfer healing brush.'
		},
		ImageOpSchemaSpec{
			op: 'clean.preview_png', family: 'clean'
			numeric_params: ['max_side']
			server_exec: true
			summary: 'Generate a downscaled PNG preview via the streaming encoder.'
		},
		ImageOpSchemaSpec{
			op: 'mask.geodesic_feather', family: 'mask'
			numeric_params: ['expand_px', 'feather_px', 'radius', 'edge_weight']
			server_exec: true
			summary: 'Edge-aware geodesic distance mask expansion and feathering.'
		},
		// Draw / Retouch family
		ImageOpSchemaSpec{
			op: 'draw.fill', family: 'draw'
			modes: ['solid', 'flood']
			numeric_params: ['opacity', 'x', 'y', 'tolerance']
			top_level_fields: ['color', 'points', 'contiguous']
			server_exec: true
			summary: 'Solid or flood-fill paint operation.'
		},
		ImageOpSchemaSpec{
			op: 'draw.gradient', family: 'draw'
			modes: ['linear', 'radial', 'conic', 'angle']
			numeric_params: ['x0', 'y0', 'x1', 'y1', 'opacity']
			top_level_fields: ['color', 'color2']
			server_exec: true
			summary: 'Linear, radial, or conic gradient fill.'
		},
		ImageOpSchemaSpec{
			op: 'draw.stroke', family: 'draw'
			modes: ['brush', 'eraser']
			numeric_params: ['opacity', 'radius', 'hardness']
			top_level_fields: ['color', 'points']
			server_exec: true
			summary: 'Brush or eraser polyline stroke.'
		},
		ImageOpSchemaSpec{
			op: 'draw.clone', family: 'draw'
			numeric_params: ['src_x', 'src_y', 'opacity', 'radius', 'hardness']
			top_level_fields: ['points']
			server_exec: true
			summary: 'Source-sampled clone stamp stroke.'
		},
		ImageOpSchemaSpec{
			op: 'draw.heal', family: 'draw'
			modes: ['normal', 'freq_sep', 'frequency']
			numeric_params: ['src_x', 'src_y', 'dst_x', 'dst_y', 'opacity', 'radius', 'hardness',
				'freq_sep', 'blur_radius']
			top_level_fields: ['points']
			server_exec: true
			summary: 'Healing brush blending source texture with destination.'
		},
		ImageOpSchemaSpec{
			op: 'draw.dodge_burn', family: 'draw'
			modes: ['dodge', 'burn']
			numeric_params: ['exposure', 'strength', 'radius', 'hardness', 'range']
			top_level_fields: ['points']
			server_exec: true
			summary: 'Local dodge (lighten) or burn (darken) brush stroke.'
		},
		ImageOpSchemaSpec{
			op: 'draw.text', family: 'draw'
			numeric_params: ['x', 'y', 'font_size']
			top_level_fields: ['text', 'color', 'fill']
			client_only: true
			summary: 'Client-side raster/layer text overlay.'
		},
		// Compositing family (server GPU/SIMD executable)
		ImageOpSchemaSpec{
			op: 'comp.clarity', family: 'comp'
			numeric_params: ['amount', 'radius', 'dirty_x', 'dirty_y', 'dirty_w', 'dirty_h']
			server_exec: true
			summary: 'Local midtone contrast enhancement.'
		},
		ImageOpSchemaSpec{
			op: 'comp.dehaze', family: 'comp'
			numeric_params: ['strength', 'patch_radius', 't0', 'dirty_x', 'dirty_y', 'dirty_w',
				'dirty_h']
			server_exec: true
			summary: 'Dark-channel atmospheric haze removal.'
		},
		ImageOpSchemaSpec{
			op: 'comp.flatten_shadows', family: 'comp'
			numeric_params: ['win_size', 'black_clip', 'white_clip', 'dirty_x', 'dirty_y',
				'dirty_w', 'dirty_h']
			server_exec: true
			summary: 'Integral-image local shadow flattening and contrast normalization.'
		},
		ImageOpSchemaSpec{
			op: 'comp.adaptive_threshold', family: 'comp'
			numeric_params: ['win_size', 'k', 'variance_mode', 'dirty_x', 'dirty_y', 'dirty_w',
				'dirty_h']
			top_level_fields: ['invert']
			server_exec: true
			summary: 'Integral-image adaptive binary thresholding.'
		},
		ImageOpSchemaSpec{
			op: 'comp.freq_color_lock', family: 'comp'
			numeric_params: ['levels', 'strength', 'dirty_x', 'dirty_y', 'dirty_w', 'dirty_h']
			top_level_fields: ['mask_b_b64']
			server_exec: true
			summary: 'Transfer low-frequency color from reference RGBA in mask_b.'
		},
		ImageOpSchemaSpec{
			op: 'comp.refine_mask', family: 'comp'
			modes: ['guided', 'grabcut', 'geodesic']
			numeric_params: ['radius', 'eps', 'subsample', 'iters', 'expand_px', 'feather_px',
				'edge_weight', 'dirty_x', 'dirty_y', 'dirty_w', 'dirty_h']
			server_exec: true
			summary: 'Edge-aware guided, GrabCut, or geodesic refinement of the active selection mask.'
		},
		ImageOpSchemaSpec{
			op: 'comp.over_linear', family: 'comp'
			numeric_params: ['dirty_x', 'dirty_y', 'dirty_w', 'dirty_h']
			top_level_fields: ['mask_b_b64', 'color2']
			server_exec: true
			summary: 'Premultiplied linear-light alpha composite over mask_b or color2.'
		},
		ImageOpSchemaSpec{
			op: 'comp.pyramid_blend', family: 'comp'
			numeric_params: ['levels', 'dirty_x', 'dirty_y', 'dirty_w', 'dirty_h']
			top_level_fields: ['mask_b_b64']
			server_exec: true
			summary: 'Multi-band Laplacian pyramid blend with mask_b using selection.'
		},
		ImageOpSchemaSpec{
			op: 'comp.gradient_clone', family: 'comp'
			numeric_params: ['mixed_gradient', 'coarse_iters', 'fine_iters', 'dirty_x', 'dirty_y',
				'dirty_w', 'dirty_h']
			top_level_fields: ['mask_b_b64']
			server_exec: true
			summary: 'Poisson gradient-domain clone into mask_b using selection.'
		},
		// Client-only SVG & Layer Stack family
		ImageOpSchemaSpec{
			op: 'svg', family: 'svg'
			top_level_fields: ['svg', 'svg_markup']
			client_only: true
			summary: 'Client-side sanitized vector SVG overlay layer.'
		},
		ImageOpSchemaSpec{
			op: 'stack.create', family: 'stack'
			numeric_params: ['opac']
			top_level_fields: ['kind', 'name', 'blend', 'ref']
			client_only: true
			summary: 'Create a new layer in the client layer stack.'
		},
		ImageOpSchemaSpec{
			op: 'stack.update', family: 'stack'
			numeric_params: ['opac']
			top_level_fields: ['target', 'blend', 'vis', 'name']
			client_only: true
			summary: 'Update opacity, blend mode, visibility, or name of a layer.'
		},
		ImageOpSchemaSpec{
			op: 'stack.delete', family: 'stack'
			top_level_fields: ['target']
			client_only: true
			summary: 'Delete a layer from the client stack.'
		},
		ImageOpSchemaSpec{
			op: 'stack.reorder', family: 'stack'
			numeric_params: ['to_index', 'index']
			top_level_fields: ['target', 'direction']
			client_only: true
			summary: 'Reorder a layer to a target stack index or relative direction.'
		},
		ImageOpSchemaSpec{
			op: 'stack.duplicate', family: 'stack'
			top_level_fields: ['target']
			client_only: true
			summary: 'Duplicate a layer in the client stack.'
		},
		ImageOpSchemaSpec{
			op: 'stack.merge', family: 'stack'
			top_level_fields: ['target', 'with']
			client_only: true
			summary: 'Merge target layer with another layer.'
		},
		ImageOpSchemaSpec{
			op: 'stack.clip_mask', family: 'stack'
			top_level_fields: ['target', 'on']
			client_only: true
			summary: 'Toggle clipping mask state on a layer.'
		},
		ImageOpSchemaSpec{
			op: 'stack.mask_attach', family: 'stack'
			numeric_params: ['feather']
			top_level_fields: ['target', 'invert', 'source']
			client_only: true
			summary: 'Attach active selection as a layer mask.'
		},
		ImageOpSchemaSpec{
			op: 'stack.align', family: 'stack'
			numeric_params: ['margin']
			top_level_fields: ['target', 'h', 'v', 'margin']
			client_only: true
			summary: 'Align a layer horizontally/vertically within the canvas.'
		},
	]
}

pub fn is_canonical_server_op(op_name string) bool {
	norm := op_name.trim_space().to_lower()
	for spec in canonical_image_op_schemas() {
		if spec.op == norm {
			return spec.server_exec
		}
	}
	return false
}

pub fn is_canonical_editor_op(op_name string) bool {
	norm := op_name.trim_space().to_lower()
	for spec in canonical_image_op_schemas() {
		if spec.op == norm {
			return spec.server_exec || spec.client_only
		}
	}
	return false
}

fn ops_json_is_numeric(v json2.Any) bool {
	return v is i64 || v is int || v is f64 || v is f32 || v is u64 || v is u32 || v is i32
		|| v is i16 || v is u16 || v is i8 || v is u8
}

fn ops_parse_opt_f32(m map[string]json2.Any, key string, fallback f32) !f32 {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if !ops_json_is_numeric(v) {
		return error('${key} must be a finite number')
	}
	f := f32(v.f64())
	if math.is_nan(f64(f)) || math.is_inf(f64(f), 0) {
		return error('${key} must be finite')
	}
	return f
}

pub fn parse_json_lora_units(any json2.Any) ![]core.LoraUnit {
	if any !is []json2.Any {
		return error('loras must be a JSON array')
	}
	mut out := []core.LoraUnit{}
	for item in any.as_array() {
		if item !is map[string]json2.Any {
			return error('each lora entry must be an object')
		}
		m := item.as_map()
		name := (m['name'] or { return error('lora entry missing name') }).str()
		weight := if 'weight' in m {
			ops_parse_opt_f32(m, 'weight', f32(1.0))!
		} else if 'scale' in m {
			ops_parse_opt_f32(m, 'scale', f32(1.0))!
		} else {
			f32(1.0)
		}
		text_w := ops_parse_opt_f32(m, 'text_weight', weight)!
		start_s := ops_parse_opt_f32(m, 'start_step', f32(0.0))!
		end_s := ops_parse_opt_f32(m, 'end_step', f32(1.0))!
		mut block_weights := []f32{}
		if bw_any := m['block_weights'] {
			if bw_any !is json2.Null {
				if bw_any !is []json2.Any {
					return error('lora block_weights must be a JSON array')
				}
				for bw_item in bw_any.as_array() {
					if !ops_json_is_numeric(bw_item) {
						return error('lora block_weights entries must be finite numbers')
					}
					bw_v := f32(bw_item.f64())
					if math.is_nan(f64(bw_v)) || math.is_inf(f64(bw_v), 0) || bw_v < f32(-4.0)
						|| bw_v > f32(4.0) {
						return error('lora block_weights entries must be finite in [-4.0, 4.0], got ${bw_v}')
					}
					block_weights << bw_v
				}
			}
		}
		out << core.LoraUnit{
			name:          name
			weight:        weight
			text_weight:   text_w
			start_step:    start_s
			end_step:      end_s
			block_weights: block_weights
		}
	}
	return out
}
