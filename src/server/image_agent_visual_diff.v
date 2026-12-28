// Adaptive VLM preview scaling, deterministic L-infinity pixel diffing,
// visual diff-heatmap rendering, and non-mutating native-res cropped zoom
// for the Agentic Image Edit Session.
module server

import diffusion
import encoding.base64
import json2
import math

const image_agent_max_preview_dim = 1400
const image_agent_max_preview_pixels = 1_300_000.0
const image_agent_max_crop_dim = 2048
const image_agent_diff_linf_threshold = 24
const image_agent_diff_noop_min_pixels = 14
const image_agent_max_sweep_layers = 6

struct AgentPixelDiffMetrics {
	valid                    bool
	changed_pixels           int
	total_pixels             int
	changed_pct              f64
	mae_luma                 f64
	changed_bbox             [4]f64
	has_changed_bbox         bool
	is_noop                  bool
	has_mask                 bool
	changed_inside_mask_pct  f64
	changed_outside_mask_pct f64
}

struct AgentCropRegionResult {
	png_b64  string
	crop_w   int
	crop_h   int
	origin_x int
	origin_y int
	scale_x  f64
	scale_y  f64
}

// Adaptive VLM preview scaling: dual-constraint scale
// f = min(1.0, 1400 / max(W, H), sqrt(1_300_000 / (W * H)))
// capping cleanly at <= 1400px max edge and <= 1.3 MP total pixels.
fn make_agent_preview_b64(rgba []u8, w int, h int) string {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ''
	}
	max_side := f64(if w >= h { w } else { h })
	total_px := f64(w) * f64(h)
	f_edge := f64(image_agent_max_preview_dim) / max_side
	f_area := math.sqrt(image_agent_max_preview_pixels / total_px)
	scale := math.min(1.0, math.min(f_edge, f_area))
	mut tw := int(math.max(1.0, math.round(f64(w) * scale)))
	mut th := int(math.max(1.0, math.round(f64(h) * scale)))
	if tw > image_agent_max_preview_dim {
		tw = image_agent_max_preview_dim
	}
	if th > image_agent_max_preview_dim {
		th = image_agent_max_preview_dim
	}
	for i64(tw) * i64(th) > i64(image_agent_max_preview_pixels) && (tw > 1 || th > 1) {
		if tw >= th && tw > 1 {
			tw--
		} else if th > 1 {
			th--
		} else {
			break
		}
	}
	mut src := diffusion.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	resized := if tw != w || th != h {
		diffusion.resize_pixels_with_mode(&src, tw, th, .just_resize)
	} else {
		src
	}
	png := diffusion.encode_png(resized.pixels, resized.width, resized.height, resized.channels) or {
		eprintln('[image-agent] warn=diff_png_encode_failed w=${resized.width} h=${resized.height}')
		return ''
	}
	return base64.encode(png)
}

fn decode_agent_mask_rgba(mask_b64 string, w int, h int) []u8 {
	if mask_b64.len == 0 || w <= 0 || h <= 0 {
		return []u8{}
	}
	sel := decode_selection_mask_b64(mask_b64, w, h) or { return []u8{} }
	if sel.len != w * h {
		return []u8{}
	}
	mut out := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		v := sel[i]
		idx := i * 4
		out[idx] = v
		out[idx + 1] = v
		out[idx + 2] = v
		out[idx + 3] = 255
	}
	return out
}

// Deterministic L-infinity channel-max pixel diff between before_rgba and after_rgba.
// Flags pixels with max(|dR|, |dG|, |dB|, |dA|) > 24, computes luma MAE (0..255),
// normalized changed_bbox [x0, y0, x1, y1], is_noop (changed_pixels < 14),
// and inside/outside mask change percentages when mask_rgba matches dimensions.
fn compute_agent_pixel_diff(before_rgba []u8, after_rgba []u8, mask_rgba []u8, w int, h int) AgentPixelDiffMetrics {
	if w <= 0 || h <= 0 {
		return AgentPixelDiffMetrics{}
	}
	expected_len := w * h * 4
	if before_rgba.len < expected_len || after_rgba.len < expected_len
		|| before_rgba.len != after_rgba.len {
		return AgentPixelDiffMetrics{}
	}
	has_mask := mask_rgba.len == before_rgba.len
	mut changed_px := 0
	mut min_x := w
	mut min_y := h
	mut max_x := -1
	mut max_y := -1
	mut luma_abs_sum := 0.0
	mut inside_total := 0
	mut outside_total := 0
	mut inside_changed := 0
	mut outside_changed := 0
	for y := 0; y < h; y++ {
		row_off := y * w
		for x := 0; x < w; x++ {
			idx := (row_off + x) * 4
			r0 := int(before_rgba[idx])
			g0 := int(before_rgba[idx + 1])
			b0 := int(before_rgba[idx + 2])
			a0 := int(before_rgba[idx + 3])
			r1 := int(after_rgba[idx])
			g1 := int(after_rgba[idx + 1])
			b1 := int(after_rgba[idx + 2])
			a1 := int(after_rgba[idx + 3])
			dr := if r1 >= r0 { r1 - r0 } else { r0 - r1 }
			dg := if g1 >= g0 { g1 - g0 } else { g0 - g1 }
			db := if b1 >= b0 { b1 - b0 } else { b0 - b1 }
			da := if a1 >= a0 { a1 - a0 } else { a0 - a1 }
			mut linf := if dr >= dg { dr } else { dg }
			if db > linf {
				linf = db
			}
			if da > linf {
				linf = da
			}
			l0 := f64(r0 * 77 + g0 * 150 + b0 * 29) / 256.0
			l1 := f64(r1 * 77 + g1 * 150 + b1 * 29) / 256.0
			luma_abs_sum += math.abs(l1 - l0)
			changed := linf > image_agent_diff_linf_threshold
			if changed {
				changed_px++
				if x < min_x {
					min_x = x
				}
				if y < min_y {
					min_y = y
				}
				if x > max_x {
					max_x = x
				}
				if y > max_y {
					max_y = y
				}
			}
			if has_mask {
				if mask_rgba[idx] >= 128 {
					inside_total++
					if changed {
						inside_changed++
					}
				} else {
					outside_total++
					if changed {
						outside_changed++
					}
				}
			}
		}
	}
	total_px := w * h
	changed_pct := (f64(changed_px) * 100.0) / f64(total_px)
	mae_luma := luma_abs_sum / f64(total_px)
	has_bbox := changed_px > 0 && max_x >= min_x && max_y >= min_y
	bbox := if has_bbox {
		[f64(min_x) / f64(w), f64(min_y) / f64(h), f64(max_x + 1) / f64(w), f64(max_y + 1) / f64(h)]!
	} else {
		[0.0, 0.0, 0.0, 0.0]!
	}
	inside_pct := if has_mask && inside_total > 0 {
		(f64(inside_changed) * 100.0) / f64(inside_total)
	} else {
		0.0
	}
	outside_pct := if has_mask && outside_total > 0 {
		(f64(outside_changed) * 100.0) / f64(outside_total)
	} else {
		0.0
	}
	return AgentPixelDiffMetrics{
		valid:                    true
		changed_pixels:           changed_px
		total_pixels:             total_px
		changed_pct:              changed_pct
		mae_luma:                 mae_luma
		changed_bbox:             bbox
		has_changed_bbox:         has_bbox
		is_noop:                  changed_px < image_agent_diff_noop_min_pixels
		has_mask:                 has_mask
		changed_inside_mask_pct:  inside_pct
		changed_outside_mask_pct: outside_pct
	}
}

fn format_agent_pixel_diff_json(m &AgentPixelDiffMetrics) string {
	if !m.valid {
		return '"changed_pct":null,"changed_bbox":null,"mae_luma":null,"is_noop":false,"changed_inside_mask_pct":null,"changed_outside_mask_pct":null'
	}
	bbox_str := if m.has_changed_bbox {
		'[${m.changed_bbox[0]:.4f},${m.changed_bbox[1]:.4f},${m.changed_bbox[2]:.4f},${m.changed_bbox[3]:.4f}]'
	} else {
		'null'
	}
	in_str := if m.has_mask { '${m.changed_inside_mask_pct:.2f}' } else { 'null' }
	out_str := if m.has_mask { '${m.changed_outside_mask_pct:.2f}' } else { 'null' }
	return '"changed_pct":${m.changed_pct:.2f},"changed_bbox":${bbox_str},"mae_luma":${m.mae_luma:.3f},"is_noop":${m.is_noop},"changed_inside_mask_pct":${in_str},"changed_outside_mask_pct":${out_str}'
}

// Renders a visual diff heatmap: dims after_rgba and blends a red/magenta highlight
// over every pixel whose L-infinity channel difference vs before_rgba exceeds 24.
fn render_agent_diff_overlay_b64(before_rgba []u8, after_rgba []u8, w int, h int) string {
	if w <= 0 || h <= 0 {
		return ''
	}
	expected_len := w * h * 4
	if before_rgba.len < expected_len || after_rgba.len < expected_len
		|| before_rgba.len != after_rgba.len {
		return ''
	}
	mut out := []u8{len: expected_len}
	denom := f64(255 - image_agent_diff_linf_threshold)
	total_px := w * h
	for i := 0; i < total_px; i++ {
		idx := i * 4
		r0 := int(before_rgba[idx])
		g0 := int(before_rgba[idx + 1])
		b0 := int(before_rgba[idx + 2])
		a0 := int(before_rgba[idx + 3])
		r1 := int(after_rgba[idx])
		g1 := int(after_rgba[idx + 1])
		b1 := int(after_rgba[idx + 2])
		a1 := int(after_rgba[idx + 3])
		dr := if r1 >= r0 { r1 - r0 } else { r0 - r1 }
		dg := if g1 >= g0 { g1 - g0 } else { g0 - g1 }
		db := if b1 >= b0 { b1 - b0 } else { b0 - b1 }
		da := if a1 >= a0 { a1 - a0 } else { a0 - a1 }
		mut linf := if dr >= dg { dr } else { dg }
		if db > linf {
			linf = db
		}
		if da > linf {
			linf = da
		}
		r_dim := f64(r1) * 0.5
		g_dim := f64(g1) * 0.5
		b_dim := f64(b1) * 0.5
		if linf > image_agent_diff_linf_threshold {
			t := f64(linf - image_agent_diff_linf_threshold) / denom
			alpha := math.min(0.85, 0.45 + 0.40 * t)
			inv := 1.0 - alpha
			out[idx] = u8(math.min(255.0, math.round(r_dim * inv + 255.0 * alpha)))
			out[idx + 1] = u8(math.min(255.0, math.round(g_dim * inv + 32.0 * alpha)))
			out[idx + 2] = u8(math.min(255.0, math.round(b_dim * inv + 144.0 * alpha)))
		} else {
			out[idx] = u8(math.round(r_dim))
			out[idx + 1] = u8(math.round(g_dim))
			out[idx + 2] = u8(math.round(b_dim))
		}
		out[idx + 3] = 255
	}
	return make_agent_preview_b64(out, w, h)
}

// Non-mutating native-resolution cropped zoom of normalized [x0, y0, x1, y1]
// capped at <= 2048px max edge, returning exact inverse mapping: orig = origin + crop * scale.
fn crop_agent_region_b64(rgba []u8, w int, h int, x0 f64, y0 f64, x1 f64, y1 f64) !AgentCropRegionResult {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return error('no_image')
	}
	for c in [x0, y0, x1, y1] {
		if math.is_nan(c) || math.is_inf(c, 0) || c < 0.0 || c > 1.0 {
			return error('invalid_region')
		}
	}
	nx0 := math.min(x0, x1)
	ny0 := math.min(y0, y1)
	nx1 := math.max(x0, x1)
	ny1 := math.max(y0, y1)
	mut px0 := int(math.floor(nx0 * f64(w)))
	mut py0 := int(math.floor(ny0 * f64(h)))
	if px0 < 0 {
		px0 = 0
	}
	if px0 >= w {
		px0 = w - 1
	}
	if py0 < 0 {
		py0 = 0
	}
	if py0 >= h {
		py0 = h - 1
	}
	mut px1 := int(math.ceil(nx1 * f64(w)))
	mut py1 := int(math.ceil(ny1 * f64(h)))
	if px1 <= px0 {
		px1 = px0 + 1
	}
	if px1 > w {
		px1 = w
	}
	if py1 <= py0 {
		py1 = py0 + 1
	}
	if py1 > h {
		py1 = h
	}
	raw_cw := px1 - px0
	raw_ch := py1 - py0
	mut crop_rgba := []u8{len: raw_cw * raw_ch * 4}
	for row := 0; row < raw_ch; row++ {
		src_off := ((py0 + row) * w + px0) * 4
		dst_off := row * raw_cw * 4
		for k := 0; k < raw_cw * 4; k++ {
			crop_rgba[dst_off + k] = rgba[src_off + k]
		}
	}
	mut out_w := raw_cw
	mut out_h := raw_ch
	if out_w > image_agent_max_crop_dim || out_h > image_agent_max_crop_dim {
		if out_w >= out_h {
			out_h = int(math.max(1.0, math.round(f64(raw_ch) * f64(image_agent_max_crop_dim) / f64(raw_cw))))
			out_w = image_agent_max_crop_dim
		} else {
			out_w = int(math.max(1.0, math.round(f64(raw_cw) * f64(image_agent_max_crop_dim) / f64(raw_ch))))
			out_h = image_agent_max_crop_dim
		}
	}
	mut src := diffusion.DecodedPixels{
		pixels:   crop_rgba
		width:    raw_cw
		height:   raw_ch
		channels: 4
	}
	final_px := if out_w != raw_cw || out_h != raw_ch {
		diffusion.resize_pixels_with_mode(&src, out_w, out_h, .just_resize)
	} else {
		src
	}
	png := diffusion.encode_png(final_px.pixels, final_px.width, final_px.height, final_px.channels) or {
		return error('encode_png_failed')
	}
	return AgentCropRegionResult{
		png_b64:  base64.encode(png)
		crop_w:   final_px.width
		crop_h:   final_px.height
		origin_x: px0
		origin_y: py0
		scale_x:  f64(raw_cw) / f64(final_px.width)
		scale_y:  f64(raw_ch) / f64(final_px.height)
	}
}

fn parse_agent_region_array(args_map map[string]json2.Any) !(bool, [4]f64) {
	raw := args_map['region'] or { return false, [0.0, 0.0, 1.0, 1.0]! }
	if raw is json2.Null {
		return false, [0.0, 0.0, 1.0, 1.0]!
	}
	if raw !is []json2.Any {
		return error('region must be a 4-number array [x0,y0,x1,y1]')
	}
	arr := raw.as_array()
	if arr.len != 4 {
		return error('region must have exactly 4 numbers [x0,y0,x1,y1]')
	}
	mut coords := [4]f64{}
	for i, item in arr {
		if !json_any_is_num(item) {
			return error('region[${i}] must be a number')
		}
		v := item.f64()
		if math.is_nan(v) || math.is_inf(v, 0) || v < 0.0 || v > 1.0 {
			return error('region[${i}] must be in [0, 1]')
		}
		coords[i] = v
	}
	return true, coords
}

fn decode_staged_layer_rgba(st &ImageAgentStagedLayer) ([]u8, int, int) {
	if st.png_b64.len == 0 {
		return []u8{}, 0, 0
	}
	px := decode_bounded_image_b64(st.png_b64, 'agent_inspect') or { return []u8{}, 0, 0 }
	rgba := to_rgba_u8(px) or { return []u8{}, 0, 0 }
	return rgba, px.width, px.height
}

fn exec_agent_inspect_layer_sweep(mut s ImageAgentSession, raw_ids []json2.Any) ImageAgentToolOutcome {
	if raw_ids.len == 0 || raw_ids.len > image_agent_max_sweep_layers {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_layer_ids'
			result_json: '{"ok":false,"error_code":"invalid_layer_ids","max":${image_agent_max_sweep_layers}}'
			summary:     'layer_ids must contain 1..${image_agent_max_sweep_layers} layer IDs'
		}
	}
	mut req_ids := []string{cap: raw_ids.len}
	for item in raw_ids {
		if item is json2.Null {
			continue
		}
		id := item.str().trim_space()
		if id.len > 0 && id !in req_ids {
			req_ids << id
		}
	}
	if req_ids.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_layer_ids'
			result_json: '{"ok":false,"error_code":"invalid_layer_ids"}'
			summary:     'layer_ids contained no valid IDs'
		}
	}
	mut visuals := []ImageAgentAttachment{cap: req_ids.len}
	mut rows := []string{cap: req_ids.len}
	mut missing := []string{}
	mut first_b64 := ''
	mut first_id := ''
	mut first_dims := ''
	s.mu.@lock()
	state_id := s.canvas_state_id()
	working_id, _, _ := agent_working_layer_meta_locked(s)
	mut inspected_working := false
	if s.base_thumb_b64.len == 0 && s.base_rgba.len >= s.base_width * s.base_height * 4
		&& s.base_width > 0 && s.base_height > 0 {
		s.base_thumb_b64 = make_agent_preview_b64(s.base_rgba, s.base_width, s.base_height)
	}
	for lid in req_ids {
		if lid == 'base' {
			if s.base_width > 0 && s.base_height > 0 && s.base_thumb_b64.len > 0 {
				if lid == working_id {
					inspected_working = true
				}
				if first_b64.len == 0 {
					first_b64 = s.base_thumb_b64
					first_id = 'base'
					first_dims = '${s.base_width}x${s.base_height}'
				}
				visuals << ImageAgentAttachment{
					b64:   s.base_thumb_b64
					label: 'Layer sweep [base] (${s.base_width}x${s.base_height}, original/base canvas):'
				}
				rows << '{"layer_id":"base","label":"base","kind":"image","width":${s.base_width},"height":${s.base_height},"committed":true}'
			} else {
				missing << lid
			}
			continue
		}
		mut matched := false
		for st in s.staged {
			if st.layer_id == lid {
				matched = true
				if st.layer_id == working_id {
					inspected_working = true
				}
				thumb := if st.thumb_b64.len > 0 {
					st.thumb_b64
				} else {
					rgba, rw, rh := decode_staged_layer_rgba(&st)
					if st.kind == 'image' {
						make_agent_preview_b64(rgba, rw, rh)
					} else {
						make_thumb_b64(rgba, rw, rh)
					}
				}
				if thumb.len > 0 {
					if first_b64.len == 0 {
						first_b64 = thumb
						first_id = st.layer_id
						first_dims = '${st.width}x${st.height}'
					}
					visuals << ImageAgentAttachment{
						b64:   thumb
						label: 'Layer sweep [${st.layer_id}] (${st.width}x${st.height}, kind=${st.kind}, label=${st.label}):'
					}
				}
				rows << '{"layer_id":${jstr(st.layer_id)},"parent_id":${jstr(st.parent_id)},"label":${jstr(st.label)},"kind":${jstr(st.kind)},"width":${st.width},"height":${st.height},"committed":${st.committed}}'
				break
			}
		}
		if !matched {
			missing << lid
		}
	}
	if inspected_working {
		s.edits_since_inspect = 0
		s.turns_since_inspect = 0
		s.stale_tracker.mark_rendered(s.canvas_epoch)
	}
	avail_ids_json := agent_valid_layer_ids_json_locked(s)
	s.mu.unlock()
	if rows.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'layer_not_found'
			result_json: '{"ok":false,"error_code":"layer_not_found","missing_layer_ids":[${missing.map(jstr(it)).join(',')}],"available_layer_ids":${avail_ids_json}}'
			summary:     'None of the requested layer_ids were found'
		}
	}
	res := '{"ok":true,"mode":"layer_sweep","state_id":${jstr(state_id)},"layers":[${rows.join(',')}],"missing_layer_ids":[${missing.map(jstr(it)).join(',')}],"attached_count":${visuals.len},"preview_max_dim":${image_agent_max_preview_dim}}'
	return ImageAgentToolOutcome{
		ok:                true
		result_json:       res
		preview_thumb_b64: first_b64
		preview_layer_id:  if visuals.len > 1 { 'sweep' } else { first_id }
		preview_dims:      first_dims
		extra_visuals:     visuals
		summary:           'Inspected ${rows.len} layer(s) in sweep'
	}
}

fn exec_agent_inspect_result(mut s ImageAgentSession, args_map map[string]json2.Any) ImageAgentToolOutcome {
	if lids_any := args_map['layer_ids'] {
		if lids_any !is json2.Null {
			if lids_any !is []json2.Any {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_layer_ids'
					result_json: '{"ok":false,"error_code":"invalid_layer_ids"}'
					summary:     'layer_ids must be an array of layer IDs'
				}
			}
			return exec_agent_inspect_layer_sweep(mut s, lids_any.as_array())
		}
	}
	has_region, region_coords := parse_agent_region_array(args_map) or {
		detail := sanitize_agent_error_detail(err.msg(), 'invalid_region')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_region'
			result_json: '{"ok":false,"error_code":"invalid_region","reason":${jstr(detail)}}'
			summary:     'Invalid inspect_result region: ${detail}'
		}
	}
	want_diff_overlay := if dv := args_map['diff_overlay'] {
		if dv is bool { dv } else { false }
	} else {
		false
	}
	want_grid := if gv := args_map['grid'] {
		if gv is bool { gv } else { false }
	} else {
		false
	}
	mut grid_step := 0.2
	if sv := args_map['grid_step'] {
		if sv !is json2.Null {
			if !json_any_is_num(sv) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_grid_step'
					result_json: '{"ok":false,"error_code":"invalid_grid_step","reason":"grid_step must be a number in [0.1, 0.5]"}'
					summary:     'Invalid grid_step: must be a number in [0.1, 0.5]'
				}
			}
			v := sv.f64()
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0.1 || v > 0.5 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_grid_step'
					result_json: '{"ok":false,"error_code":"invalid_grid_step","reason":"grid_step must be in [0.1, 0.5]"}'
					summary:     'Invalid grid_step: must be in [0.1, 0.5]'
				}
			}
			grid_step = v
		}
	}
	target_id := json_opt_str(args_map, 'layer_id', '').trim_space()
	mut found := ?ImageAgentStagedLayer(none)
	mut fallback_used := false
	mut base_w := 0
	mut base_h := 0
	mut base_rgba := []u8{}
	mut base_thumb := ''
	mut orig_ref_thumb := ''
	mut orig_img_b64 := ''
	mut mask_b64 := ''
	mut state_id := ''
	mut working_id := ''
	mut avail_ids_json := '[]'
	mut inspected_latest := false
	s.mu.@lock()
	state_id = s.canvas_state_id()
	working_id, _, _ = agent_working_layer_meta_locked(s)
	avail_ids_json = agent_valid_layer_ids_json_locked(s)
	base_w = s.base_width
	base_h = s.base_height
	base_thumb = s.base_thumb_b64
	if base_thumb.len == 0 && s.base_rgba.len >= base_w * base_h * 4 && base_w > 0 && base_h > 0 {
		base_thumb = make_agent_preview_b64(s.base_rgba, base_w, base_h)
		s.base_thumb_b64 = base_thumb
	}
	orig_ref_thumb = original_anchor_thumb_b64(s)
	orig_img_b64 = s.original_image_b64
	mask_b64 = if s.selection_b64.len > 0 { s.selection_b64 } else { s.mask_b64 }
	if target_id.len > 0 {
		for st in s.staged {
			if st.layer_id == target_id {
				found = st
				break
			}
		}
		if target_id != 'base' && found == none && ((base_w > 0 && base_h > 0) || s.staged.len > 0) {
			fallback_used = true
			found = latest_inspectable_staged_layer(s)
		}
	} else if s.staged.len > 0 {
		found = latest_inspectable_staged_layer(s)
	}
	resolved_id := if st := found {
		st.layer_id
	} else if (target_id.len == 0 || target_id == 'base' || fallback_used) && base_w > 0
		&& base_h > 0 {
		'base'
	} else {
		''
	}
	if want_diff_overlay || found == none {
		base_rgba = s.base_rgba.clone()
	}
	inspected_latest = resolved_id.len > 0 && resolved_id == working_id
	if inspected_latest {
		s.edits_since_inspect = 0
		s.turns_since_inspect = 0
	}
	s.mu.unlock()

	mut target_rgba := []u8{}
	mut target_w := 0
	mut target_h := 0
	mut out_layer_id := ''
	mut out_preview_b64 := ''
	mut out_ref_b64 := ''
	mut out_dims := ''
	mut extra_json := ''
	mut extra_visuals := []ImageAgentAttachment{}
	mut base_summary := ''
	mut base_json_body := ''

	if st := found {
		out_layer_id = st.layer_id
		out_preview_b64 = st.thumb_b64
		out_dims = '${st.width}x${st.height}'
		target_rgba, target_w, target_h = decode_staged_layer_rgba(&st)
		out_ref_b64 = if orig_ref_thumb.len > 0 && st.thumb_b64.len > 0
			&& orig_ref_thumb != st.thumb_b64 {
			orig_ref_thumb
		} else {
			''
		}
		diff_fields := format_staged_diff_fields_json(&st, base_w, base_h)
		fb_fields := if fallback_used {
			',"requested_layer_id":${jstr(target_id)},"fallback_used":true'
		} else {
			''
		}
		preview_cap := if st.kind == 'image' {
			image_agent_max_preview_dim
		} else {
			image_agent_max_thumb_dim
		}
		sum_diff := if st.diff_base_status == 'ok' && st.diff_vs_base >= 0.0 {
			'diff=${st.diff_vs_base:.2f}'
		} else {
			st.diff_base_status
		}
		base_summary = 'Inspected ${st.layer_id} (${sum_diff})'
		base_json_body = '"ok":true,"state_id":${jstr(state_id)},"layer_id":${jstr(st.layer_id)},"parent_id":${jstr(st.parent_id)},"label":${jstr(st.label)},"kind":${jstr(st.kind)},"width":${st.width},"height":${st.height},${diff_fields},"committed":${st.committed},"preview_is_downscaled_thumbnail":true,"preview_max_dim":${preview_cap}${fb_fields}'
	} else if (target_id == 'base' || target_id.len == 0 || fallback_used) && base_w > 0 && base_h > 0 {
		out_layer_id = 'base'
		out_preview_b64 = base_thumb
		out_dims = '${base_w}x${base_h}'
		target_rgba = base_rgba.clone()
		target_w = base_w
		target_h = base_h
		diff_status := if target_id == 'base' { 'base_reference' } else { 'no_staged_layer' }
		fb_fields := if fallback_used {
			',"requested_layer_id":${jstr(target_id)},"fallback_used":true'
		} else {
			''
		}
		out_ref_b64 = if orig_ref_thumb.len > 0 && base_thumb.len > 0 && orig_ref_thumb != base_thumb {
			orig_ref_thumb
		} else {
			''
		}
		base_summary = 'Inspected base canvas (${base_w}x${base_h})'
		base_json_body = '"ok":true,"state_id":${jstr(state_id)},"layer_id":"base","label":"base","kind":"image","width":${base_w},"height":${base_h},"mean_abs_diff_vs_base":0.000,"mean_abs_diff_vs_base_norm":0.0000,"mean_abs_diff_vs_prev":null,"mean_abs_diff_vs_prev_norm":null,"diff_status":${jstr(diff_status)},"committed":true,"preview_is_downscaled_thumbnail":true,"preview_max_dim":${image_agent_max_preview_dim}${fb_fields}'
	} else {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'layer_not_found'
			result_json: '{"ok":false,"error_code":"layer_not_found","available_layer_ids":${avail_ids_json}}'
			summary:     'Staged layer not found'
		}
	}

	if has_region {
		crop := crop_agent_region_b64(target_rgba, target_w, target_h, region_coords[0],
			region_coords[1], region_coords[2], region_coords[3]) or {
			detail := sanitize_agent_error_detail(err.msg(), 'crop_failed')
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_region'
				result_json: '{"ok":false,"error_code":"invalid_region","reason":${jstr(detail)}}'
				summary:     'Failed to crop region: ${detail}'
			}
		}
		out_preview_b64 = crop.png_b64
		out_dims = '${crop.crop_w}x${crop.crop_h}'
		extra_json += ',"region":[${region_coords[0]:.4f},${region_coords[1]:.4f},${region_coords[2]:.4f},${region_coords[3]:.4f}],"crop_width":${crop.crop_w},"crop_height":${crop.crop_h},"coordinate_mapping":{"origin_x":${crop.origin_x},"origin_y":${crop.origin_y},"scale_x":${crop.scale_x:.6f},"scale_y":${crop.scale_y:.6f},"formula":"orig = origin + crop * scale"}'
		base_summary += ' [zoom ${crop.crop_w}x${crop.crop_h}]'
	}

	if want_grid {
		mut grid_src_rgba := target_rgba.clone()
		mut grid_w := target_w
		mut grid_h := target_h
		if has_region && out_preview_b64.len > 0 {
			if px_c := decode_bounded_image_b64(out_preview_b64, 'agent_grid_crop') {
				if rgba_c := to_rgba_u8(px_c) {
					grid_src_rgba = rgba_c.clone()
					grid_w = px_c.width
					grid_h = px_c.height
				}
			}
		}
		if grid_w > 0 && grid_h > 0 && grid_src_rgba.len >= grid_w * grid_h * 4 {
			gridded := if has_region {
				draw_agent_coord_grid_rgba_bounds(grid_src_rgba, grid_w, grid_h, grid_step,
					math.min(region_coords[0], region_coords[2]),
					math.min(region_coords[1], region_coords[3]),
					math.max(region_coords[0], region_coords[2]),
					math.max(region_coords[1], region_coords[3]))
			} else {
				draw_agent_coord_grid_rgba(grid_src_rgba, grid_w, grid_h, grid_step)
			}
			grid_b64 := if has_region {
				if gpng := diffusion.encode_png(gridded, grid_w, grid_h, 4) {
					base64.encode(gpng)
				} else {
					''
				}
			} else {
				make_agent_preview_b64(gridded, grid_w, grid_h)
			}
			if grid_b64.len > 0 {
				out_preview_b64 = grid_b64
				extra_json += ',"grid_overlay":true,"grid_step":${grid_step:.2f}'
				base_summary += ' [grid ${grid_step:.2f}]'
			}
		}
	}

	if want_diff_overlay {
		mut ref_rgba := base_rgba.clone()
		mut ref_w := base_w
		mut ref_h := base_h
		if out_layer_id == 'base' && orig_img_b64.len > 0 {
			if px_o := decode_bounded_image_b64(orig_img_b64, 'agent_orig_diff') {
				if rgba_o := to_rgba_u8(px_o) {
					ref_rgba = rgba_o.clone()
					ref_w = px_o.width
					ref_h = px_o.height
				}
			}
		}
		if ref_w > 0 && ref_h > 0 && ref_w == target_w && ref_h == target_h
			&& ref_rgba.len == target_rgba.len {
			overlay_b64 := render_agent_diff_overlay_b64(ref_rgba, target_rgba, target_w, target_h)
			mask_rgba := decode_agent_mask_rgba(mask_b64, target_w, target_h)
			pdiff := compute_agent_pixel_diff(ref_rgba, target_rgba, mask_rgba, target_w, target_h)
			_, sev_counts := render_agent_severity_heatmap_rgba(ref_rgba, target_rgba, mask_rgba,
				target_w, target_h)
			if overlay_b64.len > 0 {
				extra_visuals << ImageAgentAttachment{
					b64:   overlay_b64
					label: 'Visual diff heatmap (L_inf > ${image_agent_diff_linf_threshold} highlighted in red/magenta) for ${out_layer_id} vs reference:'
				}
				extra_json += ',"diff_overlay_attached":true,${format_agent_pixel_diff_json(&pdiff)},"severity_slots":{"ok":${sev_counts[0]},"info":${sev_counts[1]},"bridge":${sev_counts[2]},"warning":${sev_counts[3]},"critical":${sev_counts[4]}}'
				if has_region && pdiff.has_changed_bbox {
					met_rep := evaluate_feature_metrology_1to1([
						AgentMetrologyRequirement{
							id:    'inspect_region'
							label: 'inspect_region'
							x0:    region_coords[0]
							y0:    region_coords[1]
							x1:    region_coords[2]
							y1:    region_coords[3]
						},
					], [
						AgentDetectedRegion{
							id: 'changed_bbox'
							x0: pdiff.changed_bbox[0]
							y0: pdiff.changed_bbox[1]
							x1: pdiff.changed_bbox[2]
							y1: pdiff.changed_bbox[3]
						},
					])
					extra_json += ',"metrology_passed":${met_rep.all_passed}'
				}
			} else {
				extra_json += ',"diff_overlay_attached":false,"diff_overlay_status":"encode_failed"'
			}
		} else {
			status := if ref_w <= 0 || ref_h <= 0 { 'no_reference' } else { 'dimension_mismatch' }
			extra_json += ',"diff_overlay_attached":false,"diff_overlay_status":${jstr(status)}'
		}
	}
	s.mu.@lock()
	if inspected_latest {
		s.stale_tracker.mark_rendered(s.canvas_epoch)
	}
	insp_layers := parse_client_layers_structs(s.client_layers_json)
	s.mu.unlock()
	if target_w > 0 && target_h > 0 && target_rgba.len >= target_w * target_h * 4 {
		fit_rep := evaluate_agent_visual_fit(target_rgba, target_w, target_h, insp_layers, []PromptAssistRegion{})
		extra_json += ',"fit_critic":${fit_rep.to_json()}'
	}

	return ImageAgentToolOutcome{
		ok:                    true
		result_json:           '{${base_json_body}${extra_json}}'
		preview_thumb_b64:     out_preview_b64
		preview_layer_id:      out_layer_id
		preview_dims:          out_dims
		preview_ref_thumb_b64: out_ref_b64
		extra_visuals:         extra_visuals
		summary:               base_summary
	}
}

fn agent_blend_pixel_rgba(mut rgba []u8, w int, h int, x int, y int, r u8, g u8, b u8, alpha f64) {
	if x < 0 || x >= w || y < 0 || y >= h {
		return
	}
	idx := (y * w + x) * 4
	if idx + 3 >= rgba.len {
		return
	}
	a := math.min(1.0, math.max(0.0, alpha))
	inv := 1.0 - a
	rgba[idx] = u8(math.min(255.0, math.max(0.0, math.round(f64(rgba[idx]) * inv + f64(r) * a))))
	rgba[idx + 1] = u8(math.min(255.0, math.max(0.0, math.round(f64(rgba[idx + 1]) * inv + f64(g) * a))))
	rgba[idx + 2] = u8(math.min(255.0, math.max(0.0, math.round(f64(rgba[idx + 2]) * inv + f64(b) * a))))
	rgba[idx + 3] = 255
}

fn agent_bitmap_glyph_3x5(ch u8) [5]u8 {
	return match ch {
		`0` { [u8(7), 5, 5, 5, 7]! }
		`1` { [u8(2), 6, 2, 2, 7]! }
		`2` { [u8(7), 1, 7, 4, 7]! }
		`3` { [u8(7), 1, 7, 1, 7]! }
		`4` { [u8(5), 5, 7, 1, 1]! }
		`5` { [u8(7), 4, 7, 1, 7]! }
		`6` { [u8(7), 4, 7, 5, 7]! }
		`7` { [u8(7), 1, 2, 2, 2]! }
		`8` { [u8(7), 5, 7, 5, 7]! }
		`9` { [u8(7), 5, 7, 1, 7]! }
		`.` { [u8(0), 0, 0, 0, 2]! }
		else { [u8(0), 0, 0, 0, 0]! }
	}
}

fn agent_format_grid_tick(val f64) string {
	s := '${val:.2f}'
	if s.ends_with('0') && s.len > 3 {
		return s[..s.len - 1]
	}
	return s
}

fn agent_draw_bitmap_label(mut rgba []u8, w int, h int, bx int, by int, text string, scale int) {
	if text.len == 0 || scale <= 0 {
		return
	}
	pad := scale
	glyph_w := 3 * scale
	glyph_h := 5 * scale
	spacing := scale
	text_w := text.len * glyph_w + (text.len - 1) * spacing
	box_w := text_w + pad * 2
	box_h := glyph_h + pad * 2
	mut x0 := bx
	mut y0 := by
	if x0 + box_w > w {
		x0 = w - box_w
	}
	if y0 + box_h > h {
		y0 = h - box_h
	}
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}
	for dy := 0; dy < box_h; dy++ {
		for dx := 0; dx < box_w; dx++ {
			agent_blend_pixel_rgba(mut rgba, w, h, x0 + dx, y0 + dy, 12, 16, 20, 0.82)
		}
	}
	mut cur_x := x0 + pad
	text_y := y0 + pad
	for i := 0; i < text.len; i++ {
		glyph := agent_bitmap_glyph_3x5(text[i])
		for row := 0; row < 5; row++ {
			bits := glyph[row]
			for col := 0; col < 3; col++ {
				mask := u8(1) << u8(2 - col)
				if (bits & mask) != 0 {
					for sy := 0; sy < scale; sy++ {
						for sx := 0; sx < scale; sx++ {
							agent_blend_pixel_rgba(mut rgba, w, h, cur_x + col * scale + sx,
								text_y + row * scale + sy, 255, 255, 255, 1.0)
						}
					}
				}
			}
		}
		cur_x += glyph_w + spacing
	}
}

// Draws a high-contrast semi-transparent normalized [0..1] coordinate grid
// with dark-backed 3x5 bitmap numeric labels along the top and left edges.
// Returns a new RGBA buffer without mutating the input.
fn draw_agent_coord_grid_rgba(rgba []u8, w int, h int, step f64) []u8 {
	return draw_agent_coord_grid_rgba_bounds(rgba, w, h, step, 0.0, 0.0, 1.0, 1.0)
}

fn draw_agent_coord_grid_rgba_bounds(rgba []u8, w int, h int, step f64, x0 f64, y0 f64, x1 f64, y1 f64) []u8 {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return rgba.clone()
	}
	mut s := step
	if math.is_nan(s) || math.is_inf(s, 0) || s <= 0.0 {
		s = 0.2
	}
	if s < 0.1 {
		s = 0.1
	} else if s > 0.5 {
		s = 0.5
	}
	mut out := rgba.clone()
	min_dim := if w < h { w } else { h }
	label_scale := if min_dim >= 600 { 2 } else { 1 }
	mut ticks := []f64{}
	for k := 1; k < 20; k++ {
		t := f64(k) * s
		if t >= 0.9999 {
			break
		}
		ticks << t
	}
	for t in ticks {
		mut gx := int(math.round(t * f64(w)))
		if gx < 0 {
			gx = 0
		} else if gx >= w {
			gx = w - 1
		}
		for y := 0; y < h; y++ {
			if gx + 1 < w {
				agent_blend_pixel_rgba(mut out, w, h, gx + 1, y, 12, 16, 20, 0.45)
			}
			agent_blend_pixel_rgba(mut out, w, h, gx, y, 0, 220, 255, 0.65)
		}
		mut gy := int(math.round(t * f64(h)))
		if gy < 0 {
			gy = 0
		} else if gy >= h {
			gy = h - 1
		}
		for x := 0; x < w; x++ {
			if gy + 1 < h {
				agent_blend_pixel_rgba(mut out, w, h, x, gy + 1, 12, 16, 20, 0.45)
			}
			agent_blend_pixel_rgba(mut out, w, h, x, gy, 0, 220, 255, 0.65)
		}
	}
	dx := x1 - x0
	dy := y1 - y0
	for t in ticks {
		x_label := agent_format_grid_tick(x0 + t * dx)
		y_label := agent_format_grid_tick(y0 + t * dy)
		mut gx := int(math.round(t * f64(w)))
		if gx < 0 {
			gx = 0
		} else if gx >= w {
			gx = w - 1
		}
		mut gy := int(math.round(t * f64(h)))
		if gy < 0 {
			gy = 0
		} else if gy >= h {
			gy = h - 1
		}
		agent_draw_bitmap_label(mut out, w, h, gx + 2, 2, x_label, label_scale)
		agent_draw_bitmap_label(mut out, w, h, 2, gy + 2, y_label, label_scale)
	}
	return out
}

fn parse_agent_sample_point(args_map map[string]json2.Any) !(bool, f64, f64, int) {
	raw := args_map['sample_point'] or { return false, 0.0, 0.0, 1 }
	if raw is json2.Null {
		return false, 0.0, 0.0, 1
	}
	if raw !is []json2.Any {
		return error('sample_point must be a 2-number array [x, y]')
	}
	arr := raw.as_array()
	if arr.len != 2 || !json_any_is_num(arr[0]) || !json_any_is_num(arr[1]) {
		return error('sample_point must contain exactly 2 numbers [x, y]')
	}
	nx := arr[0].f64()
	ny := arr[1].f64()
	if math.is_nan(nx) || math.is_inf(nx, 0) || math.is_nan(ny) || math.is_inf(ny, 0)
		|| nx < 0.0 || nx > 1.0 || ny < 0.0 || ny > 1.0 {
		return error('sample_point coordinates must be in [0, 1]')
	}
	mut radius := 1
	if rv := args_map['sample_radius'] {
		if rv !is json2.Null {
			if !json_any_is_num(rv) || rv.int() < 0 || rv.int() > 8 {
				return error('sample_radius must be an integer in [0, 8]')
			}
			radius = rv.int()
		}
	}
	return true, nx, ny, radius
}

// Samples the mean RGB color at normalized (nx, ny) in [0..1] over a square
// neighborhood with radius clamped to 0..8 pixels.
fn sample_agent_image_color_json(rgba []u8, w int, h int, nx f64, ny f64, radius int) string {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return '{"ok":false,"error_code":"no_image"}'
	}
	if math.is_nan(nx) || math.is_inf(nx, 0) || math.is_nan(ny) || math.is_inf(ny, 0)
		|| nx < 0.0 || nx > 1.0 || ny < 0.0 || ny > 1.0 {
		return '{"ok":false,"error_code":"invalid_coordinates"}'
	}
	mut rad := radius
	if rad < 0 {
		rad = 0
	} else if rad > 8 {
		rad = 8
	}
	mut ix := int(math.floor(nx * f64(w)))
	mut iy := int(math.floor(ny * f64(h)))
	if ix < 0 {
		ix = 0
	} else if ix >= w {
		ix = w - 1
	}
	if iy < 0 {
		iy = 0
	} else if iy >= h {
		iy = h - 1
	}
	x0 := if ix - rad > 0 { ix - rad } else { 0 }
	x1 := if ix + rad < w - 1 { ix + rad } else { w - 1 }
	y0 := if iy - rad > 0 { iy - rad } else { 0 }
	y1 := if iy + rad < h - 1 { iy + rad } else { h - 1 }
	mut sum_r := i64(0)
	mut sum_g := i64(0)
	mut sum_b := i64(0)
	mut count := i64(0)
	for y := y0; y <= y1; y++ {
		row_off := y * w
		for x := x0; x <= x1; x++ {
			idx := (row_off + x) * 4
			sum_r += i64(rgba[idx])
			sum_g += i64(rgba[idx + 1])
			sum_b += i64(rgba[idx + 2])
			count++
		}
	}
	if count <= 0 {
		return '{"ok":false,"error_code":"no_image"}'
	}
	mr := int(math.min(255.0, math.max(0.0, math.round(f64(sum_r) / f64(count)))))
	mg := int(math.min(255.0, math.max(0.0, math.round(f64(sum_g) / f64(count)))))
	mb := int(math.min(255.0, math.max(0.0, math.round(f64(sum_b) / f64(count)))))
	hex := '#${mr:02X}${mg:02X}${mb:02X}'
	luma := (0.2126 * f64(mr) + 0.7152 * f64(mg) + 0.0722 * f64(mb)) / 255.0
	return '{"ok":true,"x":${nx:.4f},"y":${ny:.4f},"px":[${ix},${iy}],"radius":${rad},"hex":${jstr(hex)},"rgb":[${mr},${mg},${mb}],"luminance":${luma:.4f}}'
}

// Deterministic pre-flight image quality audit computing luminance, clipped
// shadow/highlight percentages, mean saturation, neutral-relative color cast,
// and actionable quality warnings.
fn audit_agent_image_quality_json(rgba []u8, w int, h int) string {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return '{"ok":false,"error_code":"no_image"}'
	}
	total_px := w * h
	mut luma_sum := 0.0
	mut sat_sum := 0.0
	mut sum_r := 0.0
	mut sum_g := 0.0
	mut sum_b := 0.0
	mut shadows_clipped := 0
	mut highlights_clipped := 0
	for i := 0; i < total_px; i++ {
		idx := i * 4
		r := f64(rgba[idx])
		g := f64(rgba[idx + 1])
		b := f64(rgba[idx + 2])
		luma_255 := 0.2126 * r + 0.7152 * g + 0.0722 * b
		luma_sum += luma_255 / 255.0
		if luma_255 <= 4.0 {
			shadows_clipped++
		}
		if luma_255 >= 251.0 {
			highlights_clipped++
		}
		max_c := math.max(r, math.max(g, b))
		min_c := math.min(r, math.min(g, b))
		if max_c > 0.0 {
			sat_sum += (max_c - min_c) / max_c
		}
		sum_r += r
		sum_g += g
		sum_b += b
	}
	n := f64(total_px)
	mean_luma := luma_sum / n
	shadows_pct := (f64(shadows_clipped) * 100.0) / n
	highlights_pct := (f64(highlights_clipped) * 100.0) / n
	sat_mean := sat_sum / n
	mean_r := sum_r / (n * 255.0)
	mean_g := sum_g / (n * 255.0)
	mean_b := sum_b / (n * 255.0)
	neutral := (mean_r + mean_g + mean_b) / 3.0
	cast_r := mean_r - neutral
	cast_g := mean_g - neutral
	cast_b := mean_b - neutral
	max_cast := math.max(math.abs(cast_r), math.max(math.abs(cast_g), math.abs(cast_b)))
	mut warnings := []string{}
	if highlights_pct > 3.0 {
		warnings << 'highlights_clipped'
	}
	if shadows_pct > 8.0 {
		warnings << 'shadows_clipped'
	}
	if max_cast > 0.12 {
		warnings << 'strong_color_cast'
	}
	warn_json := warnings.map(jstr(it)).join(',')
	return '{"ok":true,"width":${w},"height":${h},"mean_luminance":${mean_luma:.4f},"shadows_clipped_pct":${shadows_pct:.2f},"highlights_clipped_pct":${highlights_pct:.2f},"saturation_mean":${sat_mean:.4f},"color_cast":{"r":${cast_r:.4f},"g":${cast_g:.4f},"b":${cast_b:.4f}},"warnings":[${warn_json}]}'
}
