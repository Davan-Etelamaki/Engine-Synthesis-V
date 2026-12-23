// Unit tests for adaptive VLM preview scaling, L-infinity pixel diffing,
// visual diff-heatmap rendering, native-res cropped zoom with inverse
// coordinate mapping, canvas_epoch tracking, and inspect_result upgrades
// (region zoom, diff_overlay, multi-layer sweep).
module server

import diffusion
import encoding.base64
import json2
import math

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

fn vdiff_decode_obj(raw string) map[string]json2.Any {
	dec := decode_json_object(raw) or { panic('expected valid JSON object: ${err} raw=${raw}') }
	return dec
}

fn test_make_agent_preview_b64_dual_constraint_scaling() {
	// 1. Small image stays native 64x48.
	small := vdiff_make_solid_rgba(64, 48, 80, 120, 160)
	small_b64 := make_agent_preview_b64(small, 64, 48)
	assert small_b64.len > 0
	small_px := decode_bounded_image_b64(small_b64, 'test_small') or { panic(err) }
	assert small_px.width == 64 && small_px.height == 48

	// 2. Edge-constrained wide image: 2800x400 -> 1400x200 (<= 1400px, <= 1.3MP).
	wide := vdiff_make_solid_rgba(2800, 400, 30, 60, 90)
	wide_b64 := make_agent_preview_b64(wide, 2800, 400)
	assert wide_b64.len > 0
	wide_px := decode_bounded_image_b64(wide_b64, 'test_wide') or { panic(err) }
	assert wide_px.width == 1400 && wide_px.height == 200
	assert i64(wide_px.width) * i64(wide_px.height) <= 1_300_000

	// 3. Area-constrained large square: 2000x2000 -> ~1140x1140 (<= 1.3MP and <= 1400px).
	sq := vdiff_make_solid_rgba(2000, 2000, 40, 80, 120)
	sq_b64 := make_agent_preview_b64(sq, 2000, 2000)
	assert sq_b64.len > 0
	sq_px := decode_bounded_image_b64(sq_b64, 'test_sq') or { panic(err) }
	assert sq_px.width <= 1400 && sq_px.height <= 1400
	assert i64(sq_px.width) * i64(sq_px.height) <= 1_300_000
	assert sq_px.width >= 1100 && sq_px.height >= 1100
}

fn test_compute_agent_pixel_diff_noop_bbox_and_mask_leakage() {
	w := 16
	h := 16
	before := vdiff_make_solid_rgba(w, h, 100, 100, 100)

	// 1. Identical images -> is_noop=true, 0% changed, mae_luma=0, no bbox.
	d0 := compute_agent_pixel_diff(before, before, []u8{}, w, h)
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
	d_small := compute_agent_pixel_diff(before, small_chg, []u8{}, w, h)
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
	d_mask := compute_agent_pixel_diff(before, after, mask, w, h)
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
	crop := crop_agent_region_b64(rgba, w, h, 0.25, 0.25, 0.75, 0.75) or { panic(err) }
	assert crop.origin_x == 20 && crop.origin_y == 15
	assert crop.crop_w == 40 && crop.crop_h == 30
	assert math.abs(crop.scale_x - 1.0) < 1e-9
	assert math.abs(crop.scale_y - 1.0) < 1e-9
	dec := decode_bounded_image_b64(crop.png_b64, 'test_crop') or { panic(err) }
	dec_rgba := to_rgba_u8(dec) or { panic(err) }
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
	big_crop := crop_agent_region_b64(big, big_w, big_h, 0.0, 0.0, 1.0, 1.0) or { panic(err) }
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
	b64 := render_agent_diff_overlay_b64(before, after, w, h)
	assert b64.len > 0
	dec := decode_bounded_image_b64(b64, 'test_overlay') or { panic(err) }
	rgba := to_rgba_u8(dec) or { panic(err) }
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
	base_png := diffusion.encode_png(base_rgba, w, h, 4) or { panic(err) }
	base_b64 := base64.encode(base_png)
	mut sess := ImageAgentSession{
		session_id:         'vdiff-inspect-test'
		original_image_b64: base_b64
		original_thumb_b64: make_agent_preview_b64(base_rgba, w, h)
		base_image_b64:     base_b64
		base_thumb_b64:     make_agent_preview_b64(base_rgba, w, h)
		base_width:         w
		base_height:        h
		base_rgba:          base_rgba
	}
	epoch := get_image_interrupt_epoch()
	mut nil_ctx := &ServerToolContext(unsafe { nil })
	assert sess.canvas_epoch == 0

	// 1. run_deterministic_ops increments canvas_epoch and emits state_id + pixel-diff fields.
	det := execute_agent_tool_call_with_ctx(mut sess, 'run_deterministic_ops',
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

	// 2. run_upscale_detail increments canvas_epoch to canvas_v2.
	up := execute_agent_tool_call_with_ctx(mut sess, 'run_upscale_detail',
		'{"scale":1.0,"sharpen_amount":0.5,"label":"Sharpen"}', epoch, 'req-vdiff-up', mut nil_ctx)
	assert up.ok
	assert sess.canvas_epoch == 2
	up_obj := vdiff_decode_obj(up.result_json)
	assert (up_obj['state_id'] or { json2.Any('') }).str() == 'canvas_v2'
	assert 'changed_pct' in up_obj && 'is_noop' in up_obj

	// 3. inspect_result with region zoom + diff_overlay=true.
	ir_zoom := execute_agent_tool_call_with_ctx(mut sess, 'inspect_result',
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
	z_imgs, _ := build_inspect_visual_attachments(&sess, ir_zoom)
	assert z_imgs.len == 3

	// 4. inspect_result with layer_ids multi-layer sweep.
	ir_sweep := execute_agent_tool_call_with_ctx(mut sess, 'inspect_result',
		'{"layer_ids":["base","S1","S2"]}', epoch, 'req-vdiff-sweep', mut nil_ctx)
	assert ir_sweep.ok
	assert ir_sweep.preview_layer_id == 'sweep'
	assert ir_sweep.extra_visuals.len == 3
	sw_obj := vdiff_decode_obj(ir_sweep.result_json)
	assert (sw_obj['mode'] or { json2.Any('') }).str() == 'layer_sweep'
	assert (sw_obj['attached_count'] or { json2.Any(0) }).int() == 3
	sw_imgs, sw_lead := build_inspect_visual_attachments(&sess, ir_sweep)
	assert sw_imgs.len == 3
	assert sw_imgs[0].label.contains('[base]')
	assert sw_imgs[1].label.contains('[S1]')
	assert sw_imgs[2].label.contains('[S2]')
	assert sw_lead.contains('multi-layer')

	// 5. System prompt includes new visual inspection & pixel-diff guidance.
	sys_prompt := build_agent_system_prompt_ex(&sess, false, false)
	assert sys_prompt.contains('<=1400px')
	assert sys_prompt.contains('diff_overlay=true')
	assert sys_prompt.contains('changed_outside_mask_pct')
	assert sys_prompt.contains('NEVER claim an edit succeeded')
}
