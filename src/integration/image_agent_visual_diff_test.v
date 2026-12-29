// Unit tests for adaptive VLM preview scaling, L-infinity pixel diffing,
// visual diff-heatmap rendering, native-res cropped zoom with inverse
// coordinate mapping, canvas_epoch tracking, and inspect_result upgrades
// (region zoom, diff_overlay, multi-layer sweep).
module integration

import diffusion.imaging
import encoding.base64
import json2
import math
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.web_tools

fn ia_vd_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn vdiff_make_solid_rgba(w int, h int, r u8, g u8, b u8) []u8 {
	mut out := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		idx := i * 4
		out[idx] = r
		out[idx + 1] = g
		out[idx + 2] = b
		out[idx + 3] = 255
	}
	return out
}

fn vdiff_make_varied_rgba(w int, h int, seed u32) []u8 {
	mut out := []u8{len: w * h * 4}
	mut s := seed * u32(0x9e3779b1) + u32(0x85ebca6b)
	for i := 0; i < w * h; i++ {
		s ^= s << 13
		s ^= s >> 17
		s ^= s << 5
		idx := i * 4
		out[idx] = u8(s & 0xff)
		out[idx + 1] = u8((s >> 8) & 0xff)
		out[idx + 2] = u8((s >> 16) & 0xff)
		out[idx + 3] = 255
	}
	return out
}

fn vdiff_decode_obj(raw string) map[string]json2.Any {
	dec := infra.decode_json_object(raw) or { panic('expected valid JSON object: ${err} raw=${raw}') }
	return dec
}

fn test_make_agent_preview_b64_dual_constraint_scaling() {
	// 1. Small image stays native 64x48 (varied pixels avoid degenerate >100x zlib ratio).
	small := vdiff_make_varied_rgba(64, 48, 1)
	small_b64 := critic.make_agent_preview_b64(small, 64, 48)
	assert small_b64.len > 0
	small_px := image_routes.decode_bounded_image_b64(small_b64, 'test_small') or { panic(err) }
	assert small_px.width == 64 && small_px.height == 48

	// 2. Edge-constrained wide image: 2800x400 -> 1400x200 (<= 1400px, <= 1.3MP).
	wide := vdiff_make_varied_rgba(2800, 400, 2)
	wide_b64 := critic.make_agent_preview_b64(wide, 2800, 400)
	assert wide_b64.len > 0
	wide_px := image_routes.decode_bounded_image_b64(wide_b64, 'test_wide') or { panic(err) }
	assert wide_px.width == 1400 && wide_px.height == 200
	assert i64(wide_px.width) * i64(wide_px.height) <= 1_300_000

	// 3. Area-constrained large square: 2000x2000 -> ~1140x1140 (<= 1.3MP and <= 1400px).
	sq := vdiff_make_varied_rgba(2000, 2000, 3)
	sq_b64 := critic.make_agent_preview_b64(sq, 2000, 2000)
	assert sq_b64.len > 0
	sq_px := image_routes.decode_bounded_image_b64(sq_b64, 'test_sq') or { panic(err) }
	assert sq_px.width <= 1400 && sq_px.height <= 1400
	assert i64(sq_px.width) * i64(sq_px.height) <= 1_300_000
	assert sq_px.width >= 1100 && sq_px.height >= 1100
}

fn test_compute_agent_pixel_diff_noop_bbox_and_mask_leakage() {
	w := 16
	h := 16
	before := vdiff_make_solid_rgba(w, h, 100, 100, 100)

	// 1. Identical images -> is_noop=true, 0% changed, mae_luma=0, no bbox.
	d0 := critic.compute_agent_pixel_diff(before, before, []u8{}, w, h)
	assert d0.valid && d0.is_noop
	assert d0.changed_pixels == 0
	assert d0.changed_pct == 0.0
	assert d0.mae_luma == 0.0
	assert !d0.has_changed_bbox

	// 2. Sub-threshold change (L_inf = 24 <= 24) and < 14 pixels above threshold -> still is_noop.
	mut small_chg := before.clone()
	for x := 0; x < 13; x++ {
		small_chg[x * 4] = 160 // delta 60 > 24, 13 pixels (< 14)
	}
	small_chg[13 * 4] = 124 // delta 24 (not > 24)
	d_small := critic.compute_agent_pixel_diff(before, small_chg, []u8{}, w, h)
	assert d_small.valid && d_small.is_noop
	assert d_small.changed_pixels == 13

	// 3. Exact bbox + inside-mask vs outside-mask leakage detection.
	// Mask covers left half (x in [0, 8), 128 pixels). Right half is outside (128 pixels).
	mut mask := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := if x < 8 { u8(255) } else { u8(0) }
			idx := (y * w + x) * 4
			mask[idx] = v
			mask[idx + 1] = v
			mask[idx + 2] = v
			mask[idx + 3] = 255
		}
	}
	mut after := before.clone()
	// Change all 128 inside-mask pixels by +100 on all channels (luma delta = 100).
	for y := 0; y < h; y++ {
		for x := 0; x < 8; x++ {
			idx := (y * w + x) * 4
			after[idx] = 200
			after[idx + 1] = 200
			after[idx + 2] = 200
		}
	}
	// Leak into 32 outside-mask pixels: x in [8, 12), y in [4, 12) -> 4 * 8 = 32 pixels (25% of 128).
	for y := 4; y < 12; y++ {
		for x := 8; x < 12; x++ {
			idx := (y * w + x) * 4
			after[idx] = 200
			after[idx + 1] = 200
			after[idx + 2] = 200
		}
	}
	d_mask := critic.compute_agent_pixel_diff(before, after, mask, w, h)
	assert d_mask.valid && !d_mask.is_noop
	assert d_mask.has_mask
	assert d_mask.changed_pixels == 160
	assert math.abs(d_mask.changed_pct - 62.5) < 0.01
	assert math.abs(d_mask.changed_inside_mask_pct - 100.0) < 0.01
	assert math.abs(d_mask.changed_outside_mask_pct - 25.0) < 0.01
	// Expected mae_luma: (160 * 100) / 256 = 62.5.
	assert math.abs(d_mask.mae_luma - 62.5) < 0.5
	// Expected bbox: x in [0, 12) -> [0.0, 0.75], y in [0, 16) -> [0.0, 1.0].
	assert d_mask.has_changed_bbox
	assert math.abs(d_mask.changed_bbox[0] - 0.0) < 1e-6
	assert math.abs(d_mask.changed_bbox[1] - 0.0) < 1e-6
	assert math.abs(d_mask.changed_bbox[2] - 0.75) < 1e-6
	assert math.abs(d_mask.changed_bbox[3] - 1.0) < 1e-6
}

fn test_crop_agent_region_b64_inverse_mapping_roundtrip() {
	// 1. Native-res crop (no downscale) with unique per-pixel coordinate encoding.
	w := 80
	h := 60
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			rgba[idx] = u8(x * 3)
			rgba[idx + 1] = u8(y * 4)
			rgba[idx + 2] = 128
			rgba[idx + 3] = 255
		}
	}
	crop := critic.crop_agent_region_b64(rgba, w, h, 0.25, 0.25, 0.75, 0.75) or { panic(err) }
	assert crop.origin_x == 20 && crop.origin_y == 15
	assert crop.crop_w == 40 && crop.crop_h == 30
	assert math.abs(crop.scale_x - 1.0) < 1e-9
	assert math.abs(crop.scale_y - 1.0) < 1e-9
	dec := image_routes.decode_bounded_image_b64(crop.png_b64, 'test_crop') or { panic(err) }
	dec_rgba := image_routes.to_rgba_u8(dec) or { panic(err) }
	assert dec.width == 40 && dec.height == 30
	// Verify inverse mapping orig = origin + crop * scale on interior sample points.
	for cy in [0, 7, 29] {
		for cx in [0, 11, 39] {
			orig_x := int(math.round(f64(crop.origin_x) + f64(cx) * crop.scale_x))
			orig_y := int(math.round(f64(crop.origin_y) + f64(cy) * crop.scale_y))
			c_idx := (cy * dec.width + cx) * 4
			assert dec_rgba[c_idx] == u8(orig_x * 3)
			assert dec_rgba[c_idx + 1] == u8(orig_y * 4)
		}
	}

	// 2. Oversized crop (> 2048px) is capped at 2048px with exact inverse scale > 1.0.
	big_w := 2400
	big_h := 120
	big := vdiff_make_solid_rgba(big_w, big_h, 50, 100, 150)
	big_crop := critic.crop_agent_region_b64(big, big_w, big_h, 0.0, 0.0, 1.0, 1.0) or { panic(err) }
	assert big_crop.crop_w == 2048
	assert big_crop.scale_x > 1.1
	assert math.abs(f64(big_crop.origin_x) + f64(big_crop.crop_w) * big_crop.scale_x - f64(big_w)) < 1e-6
}

fn test_render_agent_diff_overlay_b64_highlights_changed_pixels() {
	w := 16
	h := 16
	before := vdiff_make_solid_rgba(w, h, 80, 120, 80)
	mut after := before.clone()
	// Modify bottom-right 8x8 quadrant by +100 on green channel (L_inf = 100 > 24).
	for y := 8; y < 16; y++ {
		for x := 8; x < 16; x++ {
			idx := (y * w + x) * 4
			after[idx + 1] = 220
		}
	}
	b64 := critic.render_agent_diff_overlay_b64(before, after, w, h)
	assert b64.len > 0
	dec := image_routes.decode_bounded_image_b64(b64, 'test_overlay') or { panic(err) }
	rgba := image_routes.to_rgba_u8(dec) or { panic(err) }
	assert dec.width == w && dec.height == h
	// Unchanged pixel (0,0) is dimmed to ~50% of (80,120,80) = (40,60,40).
	assert rgba[0] <= 42 && rgba[1] <= 62 && rgba[2] <= 42
	// Changed pixel (10,10) has strong red/magenta highlight (R significantly elevated).
	c_idx := (10 * w + 10) * 4
	assert rgba[c_idx] > 140, 'expected red/magenta highlight on changed pixel, got R=${rgba[c_idx]}'
	assert rgba[c_idx] > rgba[0] + 100
}

fn test_inspect_result_region_diff_overlay_sweep_and_canvas_epoch() {
	w := 32
	h := 32
	base_rgba := vdiff_make_solid_rgba(w, h, 90, 100, 110)
	base_png := imaging.encode_png(base_rgba, w, h, 4) or { panic(err) }
	base_b64 := base64.encode(base_png)
	mut sess := image_agent.ImageAgentSession{
		session_id:         'vdiff-inspect-test'
		original_image_b64: base_b64
		original_thumb_b64: critic.make_agent_preview_b64(base_rgba, w, h)
		base_image_b64:     base_b64
		base_thumb_b64:     critic.make_agent_preview_b64(base_rgba, w, h)
		base_width:         w
		base_height:        h
		base_rgba:          base_rgba
	}
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	assert sess.canvas_epoch == 0

	// 1. run_deterministic_ops increments canvas_epoch and emits state_id + pixel-diff fields.
	det := ia_vd_exec(mut sess, 'run_deterministic_ops',
		'{"label":"Brighten","ops":[{"op":"tone.hsl","params":{"lightness":0.35}}]}', epoch,
		'req-vdiff-det', mut nil_ctx)
	assert det.ok
	assert sess.canvas_epoch == 1
	det_obj := vdiff_decode_obj(det.result_json)
	assert (det_obj['state_id'] or { json2.Any('') }).str() == 'canvas_v1'
	assert (det_obj['changed_pct'] or { json2.Any(0.0) }).f64() > 90.0
	assert (det_obj['mae_luma'] or { json2.Any(0.0) }).f64() > 10.0
	assert (det_obj['is_noop'] or { json2.Any(true) }).bool() == false
	assert 'changed_bbox' in det_obj
	assert 'changed_inside_mask_pct' in det_obj
	assert 'changed_outside_mask_pct' in det_obj

	// 2. run_upscale_detail increments canvas_epoch to canvas_v2 when output changes.
	up := ia_vd_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"sharpen_amount":0.5,"label":"Upscale"}', epoch, 'req-vdiff-up', mut nil_ctx)
	assert up.ok
	assert sess.canvas_epoch == 2
	up_obj := vdiff_decode_obj(up.result_json)
	assert (up_obj['state_id'] or { json2.Any('') }).str() == 'canvas_v2'
	assert 'changed_pct' in up_obj && 'is_noop' in up_obj

	// 3. inspect_result with region zoom + diff_overlay=true.
	ir_zoom := ia_vd_exec(mut sess, 'inspect_result',
		'{"layer_id":"S1","region":[0.25,0.25,0.75,0.75],"diff_overlay":true}', epoch,
		'req-vdiff-zoom', mut nil_ctx)
	assert ir_zoom.ok
	iz_obj := vdiff_decode_obj(ir_zoom.result_json)
	assert (iz_obj['state_id'] or { json2.Any('') }).str() == 'canvas_v2'
	assert (iz_obj['crop_width'] or { json2.Any(0) }).int() == 16
	assert (iz_obj['crop_height'] or { json2.Any(0) }).int() == 16
	assert (iz_obj['diff_overlay_attached'] or { json2.Any(false) }).bool() == true
	cm := (iz_obj['coordinate_mapping'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (cm['origin_x'] or { json2.Any(-1) }).int() == 8
	assert (cm['origin_y'] or { json2.Any(-1) }).int() == 8
	assert math.abs((cm['scale_x'] or { json2.Any(0.0) }).f64() - 1.0) < 1e-6
	assert ir_zoom.extra_visuals.len == 1
	assert ir_zoom.extra_visuals[0].label.contains('diff heatmap')
	// build_inspect_visual_attachments attaches original ref + zoomed crop + diff heatmap.
	z_imgs, _ := critic.build_inspect_visual_attachments(&sess, &ir_zoom)
	assert z_imgs.len == 3

	// 4. inspect_result with layer_ids multi-layer sweep.
	ir_sweep := ia_vd_exec(mut sess, 'inspect_result',
		'{"layer_ids":["base","S1","S2"]}', epoch, 'req-vdiff-sweep', mut nil_ctx)
	assert ir_sweep.ok
	assert ir_sweep.preview_layer_id == 'sweep'
	assert ir_sweep.extra_visuals.len == 3
	sw_obj := vdiff_decode_obj(ir_sweep.result_json)
	assert (sw_obj['mode'] or { json2.Any('') }).str() == 'layer_sweep'
	assert (sw_obj['attached_count'] or { json2.Any(0) }).int() == 3
	sw_imgs, sw_lead := critic.build_inspect_visual_attachments(&sess, &ir_sweep)
	assert sw_imgs.len == 3
	assert sw_imgs[0].label.contains('[base]')
	assert sw_imgs[1].label.contains('[S1]')
	assert sw_imgs[2].label.contains('[S2]')
	assert sw_lead.contains('multi-layer')

	// 5. System prompt includes new visual inspection & pixel-diff guidance.
	sys_prompt := critic.build_agent_system_prompt_ex(&sess, false, false)
	assert sys_prompt.contains('<=1400px')
	assert sys_prompt.contains('diff_overlay=true')
	assert sys_prompt.contains('changed_outside_mask_pct')
	assert sys_prompt.contains('NEVER claim an edit succeeded')
}

fn test_draw_agent_coord_grid_rgba_lines_labels_and_non_mutation() {
	// 1. Dark image with default step <= 0 (defaults to 0.2 -> lines at 20, 40, 60, 80).
	w := 100
	h := 100
	dark := vdiff_make_solid_rgba(w, h, 10, 10, 10)
	dark_snapshot := dark.clone()
	out_dark := critic.draw_agent_coord_grid_rgba(dark, w, h, 0.0)
	assert dark == dark_snapshot, 'draw_agent_coord_grid_rgba must not mutate input'
	assert out_dark.len == dark.len
	// Grid lines at x=20,40,60,80 and y=20,40,60,80 have high contrast vs (10,10,10).
	for pos in [20, 40, 60, 80] {
		v_idx := (50 * w + pos) * 4
		h_idx := (pos * w + 50) * 4
		assert out_dark[v_idx + 2] > 140, 'expected bright cyan grid line at x=${pos}'
		assert out_dark[h_idx + 2] > 140, 'expected bright cyan grid line at y=${pos}'
	}
	// Non-grid interior pixel (50, 50) remains untouched.
	mid_idx := (50 * w + 50) * 4
	assert out_dark[mid_idx] == 10 && out_dark[mid_idx + 1] == 10 && out_dark[mid_idx + 2] == 10
	// Top-edge label near (x=22..38, y=2..9) and left-edge label near (x=2..18, y=22..29)
	// must contain bright white (255,255,255) glyph pixels.
	mut top_white := 0
	for y := 2; y < 10; y++ {
		for x := 22; x < 40; x++ {
			idx := (y * w + x) * 4
			if out_dark[idx] == 255 && out_dark[idx + 1] == 255 && out_dark[idx + 2] == 255 {
				top_white++
			}
		}
	}
	mut left_white := 0
	for y := 22; y < 30; y++ {
		for x := 2; x < 20; x++ {
			idx := (y * w + x) * 4
			if out_dark[idx] == 255 && out_dark[idx + 1] == 255 && out_dark[idx + 2] == 255 {
				left_white++
			}
		}
	}
	assert top_white >= 10, 'expected 3x5 bitmap label pixels on top edge, got ${top_white}'
	assert left_white >= 10, 'expected 3x5 bitmap label pixels on left edge, got ${left_white}'

	// 2. Light image with step=0.25: both dark backdrop and grid lines are visible on white.
	light := vdiff_make_solid_rgba(w, h, 245, 245, 245)
	out_light := critic.draw_agent_coord_grid_rgba(light, w, h, 0.25)
	l_idx := (60 * w + 50) * 4
	assert out_light[l_idx] < 120, 'expected visible cyan grid line on light image at x=50'
	mut backdrop_dark := 0
	for y := 2; y < 10; y++ {
		for x := 27; x < 45; x++ {
			idx := (y * w + x) * 4
			if out_light[idx] < 80 && out_light[idx + 1] < 80 && out_light[idx + 2] < 80 {
				backdrop_dark++
			}
		}
	}
	assert backdrop_dark >= 10, 'expected dark label backdrop on light image, got ${backdrop_dark}'

	// 3. Step clamping: step=0.01 clamps to 0.1 (line at x=10, not x=1); step=0.9 clamps to 0.5 (line at x=50, not x=90).
	out_min := critic.draw_agent_coord_grid_rgba(dark, w, h, 0.01)
	assert out_min[(5 * w + 10) * 4 + 2] > 140
	assert out_min[(5 * w + 1) * 4 + 2] == 10
	out_max := critic.draw_agent_coord_grid_rgba(dark, w, h, 0.9)
	assert out_max[(55 * w + 50) * 4 + 2] > 140
	assert out_max[(55 * w + 90) * 4 + 2] == 10

	// 4. Negative control: empty/invalid dimensions returns safely without panic.
	empty_out := critic.draw_agent_coord_grid_rgba([]u8{}, 0, 0, 0.2)
	assert empty_out.len == 0
}

fn test_sample_agent_image_color_json_exact_hex_radius_and_bounds() {
	// 1. 4-quadrant image with exact known hex colors.
	w := 16
	h := 16
	mut quad := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			if x < 8 && y < 8 {
				quad[idx] = 0x12
				quad[idx + 1] = 0x34
				quad[idx + 2] = 0x56
			} else if x >= 8 && y < 8 {
				quad[idx] = 0xAB
				quad[idx + 1] = 0xCD
				quad[idx + 2] = 0xEF
			} else if x < 8 && y >= 8 {
				quad[idx] = 0xFF
				quad[idx + 1] = 0x00
				quad[idx + 2] = 0x80
			} else {
				quad[idx] = 0x00
				quad[idx + 1] = 0xFF
				quad[idx + 2] = 0x40
			}
			quad[idx + 3] = 255
		}
	}
	s_tl := vdiff_decode_obj(critic.sample_agent_image_color_json(quad, w, h, 0.25, 0.25, 0))
	assert (s_tl['ok'] or { json2.Any(false) }).bool() == true
	assert (s_tl['hex'] or { json2.Any('') }).str() == '#123456'
	assert (s_tl['radius'] or { json2.Any(-1) }).int() == 0
	px_tl := (s_tl['px'] or { json2.Any([]json2.Any{}) }).as_array()
	assert px_tl.len == 2 && px_tl[0].int() == 4 && px_tl[1].int() == 4
	rgb_tl := (s_tl['rgb'] or { json2.Any([]json2.Any{}) }).as_array()
	assert rgb_tl.len == 3 && rgb_tl[0].int() == 0x12 && rgb_tl[1].int() == 0x34
		&& rgb_tl[2].int() == 0x56
	exp_luma := (0.2126 * f64(0x12) + 0.7152 * f64(0x34) + 0.0722 * f64(0x56)) / 255.0
	assert math.abs((s_tl['luminance'] or { json2.Any(0.0) }).f64() - exp_luma) < 1e-3

	s_tr := vdiff_decode_obj(critic.sample_agent_image_color_json(quad, w, h, 0.75, 0.25, -5))
	assert (s_tr['ok'] or { json2.Any(false) }).bool() == true
	assert (s_tr['hex'] or { json2.Any('') }).str() == '#ABCDEF'
	assert (s_tr['radius'] or { json2.Any(-1) }).int() == 0

	s_bl := vdiff_decode_obj(critic.sample_agent_image_color_json(quad, w, h, 0.25, 0.75, 0))
	assert (s_bl['hex'] or { json2.Any('') }).str() == '#FF0080'

	s_br := vdiff_decode_obj(critic.sample_agent_image_color_json(quad, w, h, 0.75, 0.75, 0))
	assert (s_br['hex'] or { json2.Any('') }).str() == '#00FF40'

	// 2. Radius averaging + clamping (radius=99 clamped to 8; radius=1 over 3x3 average).
	mut patch := vdiff_make_solid_rgba(10, 10, 100, 100, 100)
	// Center pixel (5,5) set to (190, 100, 10) -> over 3x3 (9 pixels), mean R = (8*100+190)/9 = 110, B = (8*100+10)/9 = 90.
	c_idx := (5 * 10 + 5) * 4
	patch[c_idx] = 190
	patch[c_idx + 2] = 10
	s_rad := vdiff_decode_obj(critic.sample_agent_image_color_json(patch, 10, 10, 0.5, 0.5, 1))
	assert (s_rad['ok'] or { json2.Any(false) }).bool() == true
	assert (s_rad['radius'] or { json2.Any(-1) }).int() == 1
	rgb_rad := (s_rad['rgb'] or { json2.Any([]json2.Any{}) }).as_array()
	assert rgb_rad[0].int() == 110 && rgb_rad[1].int() == 100 && rgb_rad[2].int() == 90
	assert (s_rad['hex'] or { json2.Any('') }).str() == '#6E645A'

	s_clamp := vdiff_decode_obj(critic.sample_agent_image_color_json(patch, 10, 10, 0.5, 0.5, 99))
	assert (s_clamp['radius'] or { json2.Any(-1) }).int() == 8

	// 3. Negative controls: out-of-bounds / NaN coordinates and empty image.
	for bad in [
		critic.sample_agent_image_color_json(quad, w, h, -0.01, 0.5, 0),
		critic.sample_agent_image_color_json(quad, w, h, 0.5, 1.01, 0),
		critic.sample_agent_image_color_json(quad, w, h, math.nan(), 0.5, 0),
		critic.sample_agent_image_color_json(quad, w, h, 0.5, math.inf(1), 0),
	] {
		obj := vdiff_decode_obj(bad)
		assert (obj['ok'] or { json2.Any(true) }).bool() == false
		assert (obj['error_code'] or { json2.Any('') }).str() == 'invalid_coordinates'
	}
	no_img := vdiff_decode_obj(critic.sample_agent_image_color_json([]u8{}, 0, 0, 0.5, 0.5, 0))
	assert (no_img['ok'] or { json2.Any(true) }).bool() == false
	assert (no_img['error_code'] or { json2.Any('') }).str() == 'no_image'
}

fn test_audit_agent_image_quality_json_positive_and_negative_controls() {
	// 1. Negative control: balanced neutral mid-gray -> zero warnings, zero clipping, zero cast.
	w := 20
	h := 10
	neutral := vdiff_make_solid_rgba(w, h, 128, 128, 128)
	a_ok := vdiff_decode_obj(critic.audit_agent_image_quality_json(neutral, w, h))
	assert (a_ok['ok'] or { json2.Any(false) }).bool() == true
	assert math.abs((a_ok['mean_luminance'] or { json2.Any(0.0) }).f64() - (128.0 / 255.0)) < 1e-3
	assert (a_ok['shadows_clipped_pct'] or { json2.Any(1.0) }).f64() == 0.0
	assert (a_ok['highlights_clipped_pct'] or { json2.Any(1.0) }).f64() == 0.0
	assert (a_ok['saturation_mean'] or { json2.Any(1.0) }).f64() == 0.0
	cc_ok := (a_ok['color_cast'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert math.abs((cc_ok['r'] or { json2.Any(1.0) }).f64()) < 1e-4
	assert math.abs((cc_ok['g'] or { json2.Any(1.0) }).f64()) < 1e-4
	assert math.abs((cc_ok['b'] or { json2.Any(1.0) }).f64()) < 1e-4
	w_ok := (a_ok['warnings'] or { json2.Any([]json2.Any{}) }).as_array()
	assert w_ok.len == 0

	// 2. Positive control: highlights clipped (> 3%: 20 of 200 pixels = 10%).
	mut hi := neutral.clone()
	for i := 0; i < 20; i++ {
		idx := i * 4
		hi[idx] = 254
		hi[idx + 1] = 254
		hi[idx + 2] = 254
	}
	a_hi := vdiff_decode_obj(critic.audit_agent_image_quality_json(hi, w, h))
	assert math.abs((a_hi['highlights_clipped_pct'] or { json2.Any(0.0) }).f64() - 10.0) < 0.01
	w_hi := (a_hi['warnings'] or { json2.Any([]json2.Any{}) }).as_array().map(it.str())
	assert 'highlights_clipped' in w_hi
	assert 'shadows_clipped' !in w_hi
	assert 'strong_color_cast' !in w_hi

	// Sub-threshold highlights (2% <= 3%) -> no warning.
	mut hi_low := neutral.clone()
	for i := 0; i < 4; i++ {
		idx := i * 4
		hi_low[idx] = 255
		hi_low[idx + 1] = 255
		hi_low[idx + 2] = 255
	}
	a_hi_low := vdiff_decode_obj(critic.audit_agent_image_quality_json(hi_low, w, h))
	assert (a_hi_low['warnings'] or { json2.Any([]json2.Any{}) }).as_array().len == 0

	// 3. Positive control: shadows clipped (> 8%: 24 of 200 pixels = 12%).
	mut sh := neutral.clone()
	for i := 0; i < 24; i++ {
		idx := i * 4
		sh[idx] = 2
		sh[idx + 1] = 2
		sh[idx + 2] = 2
	}
	a_sh := vdiff_decode_obj(critic.audit_agent_image_quality_json(sh, w, h))
	assert math.abs((a_sh['shadows_clipped_pct'] or { json2.Any(0.0) }).f64() - 12.0) < 0.01
	w_sh := (a_sh['warnings'] or { json2.Any([]json2.Any{}) }).as_array().map(it.str())
	assert 'shadows_clipped' in w_sh
	assert 'highlights_clipped' !in w_sh
	assert 'strong_color_cast' !in w_sh

	// Sub-threshold shadows (5% <= 8%) -> no warning.
	mut sh_low := neutral.clone()
	for i := 0; i < 10; i++ {
		idx := i * 4
		sh_low[idx] = 0
		sh_low[idx + 1] = 0
		sh_low[idx + 2] = 0
	}
	a_sh_low := vdiff_decode_obj(critic.audit_agent_image_quality_json(sh_low, w, h))
	assert (a_sh_low['warnings'] or { json2.Any([]json2.Any{}) }).as_array().len == 0

	// 4. Positive control: strong color cast (red-heavy (220, 100, 100) -> cast_r ~ +0.31 > 0.12).
	cast_img := vdiff_make_solid_rgba(w, h, 220, 100, 100)
	a_cast := vdiff_decode_obj(critic.audit_agent_image_quality_json(cast_img, w, h))
	assert (a_cast['saturation_mean'] or { json2.Any(0.0) }).f64() > 0.5
	cc := (a_cast['color_cast'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (cc['r'] or { json2.Any(0.0) }).f64() > 0.25
	assert (cc['g'] or { json2.Any(0.0) }).f64() < -0.10
	assert (cc['b'] or { json2.Any(0.0) }).f64() < -0.10
	w_cast := (a_cast['warnings'] or { json2.Any([]json2.Any{}) }).as_array().map(it.str())
	assert 'strong_color_cast' in w_cast
	assert 'highlights_clipped' !in w_cast
	assert 'shadows_clipped' !in w_cast

	// 5. Negative control: invalid/empty image.
	a_bad := vdiff_decode_obj(critic.audit_agent_image_quality_json([]u8{}, 0, 0))
	assert (a_bad['ok'] or { json2.Any(true) }).bool() == false
	assert (a_bad['error_code'] or { json2.Any('') }).str() == 'no_image'
}

fn test_inspect_result_grid_and_analyze_image_region_live_wiring() {
	w := 100
	h := 100
	mut base_rgba := vdiff_make_solid_rgba(w, h, 20, 20, 20)
	// Top-left 50x50 quadrant painted exact #336699 for sample_point verification.
	for y := 0; y < 50; y++ {
		for x := 0; x < 50; x++ {
			idx := (y * w + x) * 4
			base_rgba[idx] = 0x33
			base_rgba[idx + 1] = 0x66
			base_rgba[idx + 2] = 0x99
		}
	}
	base_png := imaging.encode_png(base_rgba, w, h, 4) or { panic(err) }
	base_b64 := base64.encode(base_png)
	mut sess := image_agent.ImageAgentSession{
		session_id:         'vdiff-ergonomics-live'
		original_image_b64: base_b64
		original_thumb_b64: critic.make_agent_preview_b64(base_rgba, w, h)
		base_image_b64:     base_b64
		base_thumb_b64:     critic.make_agent_preview_b64(base_rgba, w, h)
		base_width:         w
		base_height:        h
		base_rgba:          base_rgba
	}
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })

	// 1. inspect_result with grid=true overlays cyan grid lines onto returned preview.
	ir_grid := ia_vd_exec(mut sess, 'inspect_result',
		'{"layer_id":"base","grid":true,"grid_step":0.25}', epoch, 'req-grid', mut nil_ctx)
	assert ir_grid.ok
	ig_obj := vdiff_decode_obj(ir_grid.result_json)
	assert (ig_obj['grid_overlay'] or { json2.Any(false) }).bool() == true
	assert math.abs((ig_obj['grid_step'] or { json2.Any(0.0) }).f64() - 0.25) < 1e-6
	g_px := image_routes.decode_bounded_image_b64(ir_grid.preview_thumb_b64, 'test_grid_out') or { panic(err) }
	g_rgba := image_routes.to_rgba_u8(g_px) or { panic(err) }
	assert g_rgba[(60 * w + 50) * 4 + 2] > 140, 'expected cyan grid line at x=50'

	// Negative: invalid grid_step fails closed.
	ir_bad_grid := ia_vd_exec(mut sess, 'inspect_result',
		'{"layer_id":"base","grid":true,"grid_step":0.01}', epoch, 'req-grid-bad', mut nil_ctx)
	assert !ir_bad_grid.ok && ir_bad_grid.error_code == 'invalid_grid_step'

	// 2. analyze_image_region with sample_point + always-present quality_audit (incl. coerced stringified sample_point).
	an := ia_vd_exec(mut sess, 'analyze_image_region',
		'{"sample_point":"[0.25, 0.25]","sample_radius":0}', epoch, 'req-an-sp', mut nil_ctx)
	assert an.ok
	an_obj := vdiff_decode_obj(an.result_json)
	sc := (an_obj['sampled_color'] or { panic('missing sampled_color') }).as_map()
	assert (sc['ok'] or { json2.Any(false) }).bool() == true
	assert (sc['hex'] or { json2.Any('') }).str() == '#336699'
	qa := (an_obj['quality_audit'] or { panic('missing quality_audit') }).as_map()
	assert (qa['ok'] or { json2.Any(false) }).bool() == true
	assert 'warnings' in qa

	// Negative: out-of-range sample_point fails closed.
	an_bad := ia_vd_exec(mut sess, 'analyze_image_region',
		'{"sample_point":[1.5,0.2]}', epoch, 'req-an-bad', mut nil_ctx)
	assert !an_bad.ok && an_bad.error_code == 'invalid_sample_point'

	// 3. Schemas advertise grid/grid_step on inspect_result and sample_point/sample_radius on analyze_image_region.
	schemas := image_agent.image_agent_tool_schemas_json_ex(false, false)
	assert schemas.contains('"grid_step"')
	assert schemas.contains('"sample_point"')
	assert schemas.contains('"sample_radius"')

	// 4. Alpha-only cutout edit must NOT be flagged is_noop:true, and overlay must highlight it.
	mut after_cutout := base_rgba.clone()
	for y := 0; y < 20; y++ {
		for x := 0; x < 20; x++ {
			after_cutout[(y * w + x) * 4 + 3] = 0
		}
	}
	adiff := critic.compute_agent_pixel_diff(base_rgba, after_cutout, []u8{}, w, h)
	assert adiff.valid && !adiff.is_noop && adiff.changed_pixels == 400
	ov_b64 := critic.render_agent_diff_overlay_b64(base_rgba, after_cutout, w, h)
	assert ov_b64.len > 0

	// 5. inspect_result decodes target_rgba on staged layers (emitting fit_critic),
	// only resets edits_since_inspect when inspecting latest working layer, and
	// uses canvas-space labels on crop-mode grids.
	_ = sess.stage_layer('Cutout', 'image', after_cutout, w, h, 'base') or { panic(err) }
	sess.edits_since_inspect = 2
	sess.canvas_epoch = 1
	sess.stale_tracker.mark_mutated(1)
	ir_old := ia_vd_exec(mut sess, 'inspect_result', '{"layer_id":"base"}',
		epoch, 'req-ir-old', mut nil_ctx)
	assert ir_old.ok && sess.edits_since_inspect == 2
	ir_latest := ia_vd_exec(mut sess, 'inspect_result', '{"layer_id":"S1"}',
		epoch, 'req-ir-latest', mut nil_ctx)
	assert ir_latest.ok && sess.edits_since_inspect == 0
	assert ir_latest.result_json.contains('"fit_critic":')

	// Crop-mode grid produces canvas-space labels different from [0..1] labels.
	crop_grid := critic.draw_agent_coord_grid_rgba_bounds(base_rgba, w, h, 0.5, 0.2, 0.4, 0.8, 0.9)
	unit_grid := critic.draw_agent_coord_grid_rgba(base_rgba, w, h, 0.5)
	assert crop_grid != unit_grid

	// Out-of-range sample_radius fails closed.
	an_bad_rad := ia_vd_exec(mut sess, 'analyze_image_region',
		'{"sample_point":[0.5,0.5],"sample_radius":9}', epoch, 'req-an-rad', mut nil_ctx)
	assert !an_bad_rad.ok && an_bad_rad.error_code == 'invalid_sample_point'
}
