// Scope: Unit and wire-contract tests for POST /v1/image/ops and ops.execute_image_ops_batch.
// Targets: tone.*, fx.*, style.set, sel.*, xform.*, draw.*, transactional rollback, HTTP route JSON.
// Invariants: lock-free execution, fail-closed unknown op with error_op_index, real pixel/mask mutations.
// Roofline: host-side RGBA u8 batch ops + PNG base64 HTTP route round-trip validation.
module image_routes

import diffusion.imaging
import diffusion.ops
import encoding.base64
import json2
import math
import net.http
import os
import server.image_agent
import time

fn ops_make_test_rgba(w int, h int) []u8 {
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			b := (y * w + x) * 4
			if x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4 {
				px[b], px[b + 1], px[b + 2], px[b + 3] = 180, 70, 90, 255
			} else {
				px[b], px[b + 1], px[b + 2], px[b + 3] = u8(40 + (x * 120) / w), u8(60 + (y * 100) / h), 140, 255
			}
		}
	}
	return px
}

fn ops_make_test_png_b64(w int, h int) string {
	raw := imaging.encode_png(ops_make_test_rgba(w, h), w, h, 4) or { panic(err) }
	return base64.encode(raw)
}

fn ops_pixel_diff_count(a []u8, b []u8) int {
	if a.len != b.len {
		return -1
	}
	mut diff := 0
	for i := 0; i < a.len; i++ {
		if a[i] != b[i] {
			diff++
		}
	}
	return diff
}

fn test_image_ops_tone_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)

	r_lvl := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [ops.ImageOpItem{ op: 'tone.levels', params: { 'in_black': 0.1, 'in_white': 0.9, 'gamma': 1.4 } }]
	})
	assert r_lvl.ok, 'tone.levels failed: ${r_lvl.error_reason}'
	assert r_lvl.applied_count == 1 && ops_pixel_diff_count(rgba, r_lvl.rgba) > 0

	r_crv := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [ops.ImageOpItem{ op: 'tone.curves', points: [f32(0.0), 0.0, 0.5, 0.75, 1.0, 1.0] }]
	})
	assert r_crv.ok, 'tone.curves failed: ${r_crv.error_reason}'
	assert ops_pixel_diff_count(rgba, r_crv.rgba) > 0

	r_chain := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{ op: 'tone.white_balance', params: { 'temp': 0.35, 'tint': -0.2 } },
			ops.ImageOpItem{ op: 'tone.balance', params: { 'exposure': 0.3, 'contrast': 0.2 } },
			ops.ImageOpItem{ op: 'tone.hsl', params: { 'hue': 20.0, 'saturation': 0.25 } },
			ops.ImageOpItem{ op: 'tone.shadow_highlight', params: { 'shadows': 0.25, 'highlights': -0.2 } },
			ops.ImageOpItem{ op: 'tone.colorize', params: { 'hue': 210.0, 'saturation': 0.6 } },
			ops.ImageOpItem{ op: 'tone.gradient_map', color: [f32(10.0), 20.0, 60.0, 255.0]!, color2: [f32(240.0), 220.0, 120.0, 255.0]! },
			ops.ImageOpItem{ op: 'tone.quantize', params: { 'levels': 6.0 } },
			ops.ImageOpItem{ op: 'tone.desaturate', mode: 'luma' },
			ops.ImageOpItem{ op: 'tone.auto_balance' },
		]
	})
	assert r_chain.ok, 'tone chain failed: ${r_chain.error_reason}'
	assert r_chain.applied_count == 9 && ops_pixel_diff_count(rgba, r_chain.rgba) > 0
}

fn test_image_ops_fx_and_style_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)
	res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{ op: 'fx.sharpen', params: { 'radius': 1.5, 'amount': 1.2 } },
			ops.ImageOpItem{ op: 'fx.blur', mode: 'gaussian', params: { 'radius': 2.0 } },
			ops.ImageOpItem{ op: 'fx.blur', mode: 'motion', params: { 'radius': 3.0, 'angle_deg': 45.0 } },
			ops.ImageOpItem{ op: 'fx.blur', mode: 'surface', params: { 'radius': 2.0, 'threshold': 20.0 } },
			ops.ImageOpItem{ op: 'fx.vignette', params: { 'amount': 0.6 } },
			ops.ImageOpItem{ op: 'fx.grain', params: { 'amount': 0.15, 'seed': 7.0 } },
			ops.ImageOpItem{ op: 'fx.pixelate', params: { 'cell_size': 4.0 } },
			ops.ImageOpItem{ op: 'style.set', mode: 'drop_shadow', color: [f32(0.0), 0.0, 0.0, 255.0]!, params: { 'offset_x': 2.0, 'offset_y': 2.0, 'radius': 2.0 } },
		]
	})
	assert res.ok, 'fx/style chain failed: ${res.error_reason}'
	assert res.applied_count == 8 && ops_pixel_diff_count(rgba, res.rgba) > 0
}

fn test_image_ops_selection_and_xform_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)

	r_sel := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{ op: 'sel.shape', mode: 'rect', params: { 'x': 0.25, 'y': 0.25, 'w': 0.5, 'h': 0.5 } },
			ops.ImageOpItem{ op: 'sel.modify', mode: 'grow', params: { 'radius': 1.0 } },
			ops.ImageOpItem{ op: 'sel.modify', mode: 'invert' },
		]
	})
	assert r_sel.ok, 'sel.shape+modify failed: ${r_sel.error_reason}'
	assert r_sel.selection_active && r_sel.selection_coverage > 0.1 && r_sel.selection_coverage < 0.99

	r_wand := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [ops.ImageOpItem{ op: 'sel.wand', params: { 'x': 0.5, 'y': 0.5, 'tolerance': 15.0 } }]
	})
	assert r_wand.ok && r_wand.selection_active
	assert r_wand.selection_bbox[2] == 12 && r_wand.selection_bbox[3] == 12

	r_xform := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{ op: 'xform.perspective', points: [f32(0.05), 0.0, 0.95, 0.0, 1.0, 1.0, 0.0, 1.0] },
			ops.ImageOpItem{ op: 'xform.liquify', mode: 'push', params: { 'cx': 0.5, 'cy': 0.5, 'dx': 0.1, 'dy': 0.05, 'radius': 0.25, 'strength': 0.7 } },
			ops.ImageOpItem{ op: 'xform.crop', params: { 'x': 0.0, 'y': 0.0, 'w': 0.5, 'h': 0.5 } },
		]
	})
	assert r_xform.ok && r_xform.width == 12 && r_xform.height == 12
}

fn test_image_ops_draw_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)
	res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{ op: 'draw.fill', mode: 'flood', color: [f32(255.0), 200.0, 0.0, 255.0]!, params: { 'x': 0.5, 'y': 0.5, 'tolerance': 15.0 } },
			ops.ImageOpItem{ op: 'draw.gradient', mode: 'linear', color: [f32(20.0), 40.0, 80.0, 255.0]!, color2: [f32(220.0), 180.0, 40.0, 255.0]!, params: { 'opacity': 0.35 } },
			ops.ImageOpItem{ op: 'draw.stroke', mode: 'brush', color: [f32(10.0), 240.0, 30.0, 255.0]!, points: [f32(0.1), 0.1, 0.4, 0.4], params: { 'radius': 2.0 } },
			ops.ImageOpItem{ op: 'draw.clone', points: [f32(0.75), 0.75], params: { 'src_x': 0.25, 'src_y': 0.25, 'radius': 3.0 } },
			ops.ImageOpItem{ op: 'draw.heal', points: [f32(0.6), 0.6], params: { 'src_x': 0.2, 'src_y': 0.2, 'radius': 3.0 } },
			ops.ImageOpItem{ op: 'draw.dodge_burn', mode: 'dodge', points: [f32(0.3), 0.7], params: { 'radius': 3.0, 'exposure': 0.5 } },
		]
	})
	assert res.ok, 'draw chain failed: ${res.error_reason}'
	assert res.applied_count == 6 && ops_pixel_diff_count(rgba, res.rgba) > 0
}

fn test_image_ops_http_route_and_transactional_rollback() {
	png_b64 := ops_make_test_png_b64(24, 24)
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})

	assert dispatch_image_ops_http_request(mut irh, http.Request{ method: .get, url: '/v1/image/ops' }).status_code == 405

	body_ok := '{"image_b64":"${png_b64}","ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}},{"op":"tone.levels","params":{"gamma":1.3}},{"op":"fx.vignette","params":{"amount":0.4}}]}'
	r_ok := dispatch_image_ops_http_request(mut irh, http.Request{ method: .post, url: '/v1/image/ops', data: body_ok })
	assert r_ok.status_code == 200, 'expected 200, got ${r_ok.status_code}: ${r_ok.body}'
	m_ok := (json2.decode[json2.Any](r_ok.body) or { panic(err) }).as_map()
	assert (m_ok['ok'] or { panic('missing ok') }).bool() == true
	assert (m_ok['width'] or { panic('missing width') }).int() == 24
	assert (m_ok['height'] or { panic('missing height') }).int() == 24
	assert (m_ok['applied_count'] or { panic('missing applied_count') }).int() == 3
	assert (m_ok['selection_active'] or { panic('missing selection_active') }).bool() == true
	assert (m_ok['selection_coverage'] or { panic('missing selection_coverage') }).f64() > 0.2
	assert (m_ok['selection_b64'] or { panic('missing selection_b64') }).str().len > 0
	assert (m_ok['image_b64'] or { panic('missing image_b64') }).str().len > 0

	// Direct handle_image_ops_with_state call covers invalid JSON fail-closed path.
	bad_code, bad_json := handle_image_ops_with_state(mut irh, '{not-json')
	assert bad_code == 400 && bad_json.contains('"ok":false')

	// Fail-closed unknown op at index 1 returns HTTP 400 with exact error_op_index.
	body_bad := '{"image_b64":"${png_b64}","ops":[{"op":"tone.levels","params":{"gamma":1.2}},{"op":"bogus.unknown_op"}]}'
	r_bad := dispatch_image_ops_http_request(mut irh, http.Request{ method: .post, url: '/v1/image/ops', data: body_bad })
	assert r_bad.status_code == 400, 'expected 400, got ${r_bad.status_code}: ${r_bad.body}'
	m_bad := (json2.decode[json2.Any](r_bad.body) or { panic(err) }).as_map()
	assert (m_bad['ok'] or { panic('missing ok') }).bool() == false
	assert (m_bad['error_op_index'] or { panic('missing error_op_index') }).int() == 1
	assert (m_bad['op'] or { panic('missing op') }).str() == 'bogus.unknown_op'
	assert (m_bad['reason'] or { panic('missing reason') }).str().contains('unknown')
}

fn ops_http_post_ok(mut irh ImageRoutesHandler, body string, label string) map[string]json2.Any {
	r := dispatch_image_ops_http_request(mut irh, http.Request{ method: .post, url: '/v1/image/ops', data: body })
	assert r.status_code == 200, '${label}: expected 200, got ${r.status_code}: ${r.body}'
	m := (json2.decode[json2.Any](r.body) or { panic('${label}: invalid JSON: ${err}') }).as_map()
	assert (m['ok'] or { panic('${label}: missing ok') }).bool() == true
	assert (m['image_b64'] or { panic('${label}: missing image_b64') }).str().len > 0
	return m
}

fn test_image_ops_http_all_dock_tools_and_quick_ops() {
	png_b64 := ops_make_test_png_b64(24, 24)
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})

	// 1. All sel.shape modes (rect, ellipse, lasso), sel.wand, sel.color_range, sel.subject.
	sel_cases := [
		'{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}',
		'{"op":"sel.shape","mode":"ellipse","params":{"cx":0.5,"cy":0.5,"rx":0.25,"ry":0.25}}',
		'{"op":"sel.shape","mode":"lasso","points":[0.2,0.2,0.8,0.2,0.8,0.8,0.2,0.8]}',
		'{"op":"sel.wand","contiguous":true,"params":{"x":0.5,"y":0.5,"tolerance":15}}',
		'{"op":"sel.color_range","color":[180,70,90,255],"params":{"tolerance":20}}',
		'{"op":"sel.subject"}',
	]
	for op_json in sel_cases {
		body := '{"image_b64":"${png_b64}","ops":[${op_json}]}'
		m := ops_http_post_ok(mut irh, body, op_json)
		assert (m['applied_count'] or { panic('missing applied_count') }).int() == 1
		assert (m['selection_active'] or { panic('missing selection_active') }).bool() == true, '${op_json}: expected selection_active=true'
		assert (m['selection_b64'] or { panic('missing selection_b64') }).str().len > 0
	}

	// 2. sel.modify modes (invert, grow, shrink, feather, clear) starting from active rect selection.
	rect_op := '{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}'
	for mod_op in [
		'{"op":"sel.modify","mode":"invert"}',
		'{"op":"sel.modify","mode":"grow","params":{"radius":4}}',
		'{"op":"sel.modify","mode":"shrink","params":{"radius":4}}',
		'{"op":"sel.modify","mode":"feather","params":{"radius":6}}',
		'{"op":"sel.modify","mode":"clear"}',
	] {
		body := '{"image_b64":"${png_b64}","ops":[${rect_op},${mod_op}]}'
		m := ops_http_post_ok(mut irh, body, mod_op)
		assert (m['applied_count'] or { panic('missing applied_count') }).int() == 2
		if mod_op.contains('"clear"') {
			assert (m['selection_active'] or { panic('missing selection_active') }).bool() == false
		} else {
			assert (m['selection_active'] or { panic('missing selection_active') }).bool() == true
		}
	}

	// 3. All draw.* dock tool payloads (stroke brush/eraser, clone, heal, dodge_burn dodge/burn, fill, gradient linear/radial/conic).
	draw_ops := [
		'{"op":"draw.stroke","mode":"brush","color":[10,240,30,255],"points":[0.1,0.1,0.4,0.4],"params":{"radius":2,"hardness":0.8,"opacity":0.9}}',
		'{"op":"draw.stroke","mode":"brush","color":[255,40,40,255],"points":[[0.25,0.35],[0.75,0.35]],"params":{"radius":2,"hardness":0.8,"opacity":0.9}}',
		'{"op":"draw.stroke","mode":"eraser","color":[0,0,0,255],"points":[0.1,0.1,0.4,0.4],"params":{"radius":2,"hardness":0.8,"opacity":1}}',
		'{"op":"draw.clone","points":[0.75,0.75],"params":{"src_x":0.25,"src_y":0.25,"radius":3,"hardness":0.7,"opacity":1}}',
		'{"op":"draw.heal","points":[0.6,0.6],"params":{"src_x":0.2,"src_y":0.2,"radius":3,"hardness":0.7,"opacity":1}}',
		'{"op":"draw.dodge_burn","mode":"dodge","points":[0.3,0.7],"params":{"radius":3,"hardness":0.7,"exposure":0.5,"range":1}}',
		'{"op":"draw.dodge_burn","mode":"burn","points":[0.7,0.3],"params":{"radius":3,"hardness":0.7,"exposure":0.5,"range":1}}',
		'{"op":"draw.fill","mode":"flood","contiguous":true,"color":[255,200,0,255],"params":{"x":0.5,"y":0.5,"tolerance":15,"opacity":1}}',
		'{"op":"draw.gradient","mode":"linear","color":[20,40,80,255],"color2":[220,180,40,255],"params":{"x0":0.0,"y0":0.0,"x1":1.0,"y1":1.0,"opacity":0.5}}',
		'{"op":"draw.gradient","mode":"radial","color":[255,255,255,255],"color2":[0,0,0,255],"params":{"x0":0.5,"y0":0.5,"x1":1.0,"y1":0.5,"opacity":0.5}}',
		'{"op":"draw.gradient","mode":"conic","color":[255,0,0,255],"color2":[0,0,255,255],"params":{"x0":0.5,"y0":0.5,"x1":1.0,"y1":0.5,"opacity":0.5}}',
	]
	for op_json in draw_ops {
		body := '{"image_b64":"${png_b64}","ops":[${op_json}]}'
		m := ops_http_post_ok(mut irh, body, op_json)
		assert (m['applied_count'] or { panic('missing applied_count') }).int() == 1
	}

	// 4. xform.crop verifies reduced output dimensions.
	m_crop := ops_http_post_ok(mut irh, '{"image_b64":"${png_b64}","ops":[{"op":"xform.crop","params":{"x":0.0,"y":0.0,"w":0.5,"h":0.5}}]}',
		'xform.crop')
	assert (m_crop['width'] or { panic('missing width') }).int() == 12
	assert (m_crop['height'] or { panic('missing height') }).int() == 12

	// 5. xform.basic (flip_h, rotate_deg+skew_x), xform.perspective, xform.liquify (push, bloat, pinch, swirl)
	//    must all succeed AND preserve selection_active == true on top of an active selection.
	xform_sel_cases := [
		'{"op":"xform.basic","mode":"flip_h","params":{"flip_h":1}}',
		'{"op":"xform.basic","params":{"rotate_deg":15,"scale_x":1.05,"scale_y":1.05,"skew_x":0.1,"skew_y":0.0}}',
		'{"op":"xform.perspective","points":[0.05,0.0,0.95,0.0,1.0,1.0,0.0,1.0]}',
		'{"op":"xform.liquify","mode":"push","params":{"cx":0.5,"cy":0.5,"dx":0.1,"dy":0.05,"radius":0.25,"strength":0.7}}',
		'{"op":"xform.liquify","mode":"bloat","params":{"cx":0.5,"cy":0.5,"dx":0.0,"dy":0.0,"radius":0.25,"strength":0.6}}',
		'{"op":"xform.liquify","mode":"pinch","params":{"cx":0.5,"cy":0.5,"dx":0.0,"dy":0.0,"radius":0.25,"strength":0.6}}',
		'{"op":"xform.liquify","mode":"swirl","params":{"cx":0.5,"cy":0.5,"dx":0.0,"dy":0.0,"radius":0.25,"strength":0.6}}',
	]
	for op_json in xform_sel_cases {
		body := '{"image_b64":"${png_b64}","ops":[${rect_op},${op_json}]}'
		m := ops_http_post_ok(mut irh, body, op_json)
		assert (m['applied_count'] or { panic('missing applied_count') }).int() == 2
		assert (m['selection_active'] or { panic('missing selection_active') }).bool() == true, '${op_json}: must preserve selection_active=true'
	}

	// 6. Fixed quick-op names succeed end-to-end.
	quick_ok := '{"image_b64":"${png_b64}","ops":[{"op":"tone.shadow_highlight","params":{"shadows":0.25,"highlights":-0.2}},{"op":"fx.sharpen","params":{"radius":1.5,"amount":1.2}},{"op":"sel.subject"}]}'
	m_quick := ops_http_post_ok(mut irh, quick_ok, 'fixed quick ops')
	assert (m_quick['applied_count'] or { panic('missing applied_count') }).int() == 3
	assert (m_quick['selection_active'] or { panic('missing selection_active') }).bool() == true

	// 7. Negative test: bogus legacy quick-op names must fail closed with HTTP 400.
	for bad_op in ['tone.shadows_highlights', 'fx.unsharp_mask', 'sel.cutout'] {
		body_bad := '{"image_b64":"${png_b64}","ops":[{"op":"${bad_op}"}]}'
		r_bad := dispatch_image_ops_http_request(mut irh, http.Request{ method: .post, url: '/v1/image/ops', data: body_bad })
		assert r_bad.status_code == 400, '${bad_op}: expected 400, got ${r_bad.status_code}: ${r_bad.body}'
		m_bad := (json2.decode[json2.Any](r_bad.body) or { panic(err) }).as_map()
		assert (m_bad['ok'] or { panic('missing ok') }).bool() == false
		assert (m_bad['error_op_index'] or { panic('missing error_op_index') }).int() == 0
		assert (m_bad['op'] or { panic('missing op') }).str() == bad_op
	}

	// 8. Nested points [[x0,y0],[x1,y1]] parse identically to flat [x0,y0,x1,y1] on draw.stroke.
	nested_raw := json2.decode[json2.Any]('{"op":"draw.stroke","mode":"brush","color":[255,40,40,255],"points":[[0.25,0.35],[0.75,0.35]],"params":{"radius":2}}') or {
		panic(err)
	}
	nested_item := parse_image_op_item(nested_raw, 24, 24) or { panic(err) }
	assert nested_item.points.len == 4, 'expected 4 flattened coords, got ${nested_item.points.len}'
	assert nested_item.points[0] == f32(0.25) && nested_item.points[1] == f32(0.35)
		&& nested_item.points[2] == f32(0.75) && nested_item.points[3] == f32(0.35)
}

fn prompt_assist_editor_op_allowlist() []string {
	mut out := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if ops.is_canonical_editor_op(spec.op) {
			out << spec.op
		}
	}
	return out
}

fn ops_extract_admin_js_op_names(js string) []string {
	mut found := map[string]bool{}
	for marker in ['runQuickOp([', 'pcRunOp(['] {
		mut pos := 0
		for {
			idx := js.index_after(marker, pos) or { break }
			pos = idx + marker.len
			window_end := if idx + 240 < js.len { idx + 240 } else { js.len }
			seg := js[idx..window_end]
			op_idx := seg.index("op: '") or { continue }
			rest := seg[op_idx + 5..]
			end_q := rest.index("'") or { continue }
			op_name := rest[..end_q].trim_space().to_lower()
			if op_name.len > 0 {
				found[op_name] = true
			}
		}
	}
	mut out := found.keys()
	out.sort()
	return out
}

fn test_image_ops_canonical_schema_totality_and_bijection() {
	schemas := ops.canonical_image_op_schemas()
	assert schemas.len > 0, 'canonical schema table must be non-empty'

	// 1. No duplicate op names; flags are mutually exclusive and cover every entry.
	mut schema_set := map[string]bool{}
	for spec in schemas {
		assert spec.op.len > 0 && spec.op == spec.op.to_lower()
		assert spec.op !in schema_set, 'duplicate op in canonical_image_op_schemas: ${spec.op}'
		schema_set[spec.op] = true
		assert spec.server_exec != spec.client_only, '${spec.op}: must be either server_exec or client_only'
		assert ops.is_canonical_editor_op(spec.op)
		assert ops.is_canonical_server_op(spec.op) == spec.server_exec
	}
	assert !ops.is_canonical_server_op('bogus.unknown_op')
	assert !ops.is_canonical_editor_op('bogus.unknown_op')
	assert !ops.is_canonical_server_op('stack.create')
	assert ops.is_canonical_editor_op('stack.create')

	// 2. Bijection with prompt_assist_editor_op_allowlist (zero drift).
	allowlist := prompt_assist_editor_op_allowlist()
	assert allowlist.len == schemas.len, 'allowlist len ${allowlist.len} != schema len ${schemas.len}'
	mut allow_set := map[string]bool{}
	for op_name in allowlist {
		assert op_name in schema_set, 'allowlist op missing from schema: ${op_name}'
		allow_set[op_name] = true
	}
	for spec in schemas {
		assert spec.op in allow_set, 'schema op missing from allowlist: ${spec.op}'
	}

	// 3. Every server_exec op in canonical_image_op_schemas() is accepted by image_ops_exec.v.
	w, h := 16, 16
	rgba := ops_make_test_rgba(w, h)
	for spec in schemas {
		if !spec.server_exec {
			continue
		}
		item := match spec.op {
			'style.set' {
				ops.ImageOpItem{ op: spec.op, mode: 'drop_shadow' }
			}
			'sel.shape' {
				ops.ImageOpItem{
					op: spec.op
					mode: 'rect'
					params: { 'x1': 0.25, 'y1': 0.25, 'x2': 0.75, 'y2': 0.75 }
				}
			}
			'sel.modify' {
				ops.ImageOpItem{ op: spec.op, mode: 'invert' }
			}
			'sel.bool' {
				ops.ImageOpItem{ op: spec.op, mode: 'union', mask_b: []u8{len: w * h} }
			}
			'xform.perspective' {
				ops.ImageOpItem{
					op: spec.op
					points: [f32(0.05), 0.0, 0.95, 0.0, 1.0, 1.0, 0.0, 1.0]
				}
			}
			'comp.freq_color_lock', 'comp.pyramid_blend', 'comp.gradient_clone' {
				ops.ImageOpItem{ op: spec.op, mask_b: rgba }
			}
			'draw.stroke', 'draw.clone', 'draw.heal', 'draw.dodge_burn' {
				ops.ImageOpItem{ op: spec.op, points: [f32(0.25), 0.25, 0.5, 0.5] }
			}
			'clean.content_aware_fill' {
				ops.ImageOpItem{ op: spec.op, params: { 'patch_size': 3.0 } }
			}
			else {
				ops.ImageOpItem{ op: spec.op }
			}
		}
		batch_mask := if spec.op in ['clean.content_aware_fill', 'clean.spot_heal'] {
			mut hole := []u8{len: w * h}
			for hy := 7; hy < 9; hy++ {
				for hx := 7; hx < 9; hx++ {
					hole[hy * w + hx] = 255
				}
			}
			hole
		} else if spec.op in ['comp.refine_mask', 'comp.pyramid_blend', 'comp.gradient_clone',
			'mask.geodesic_feather'] {
			[]u8{len: w * h, init: 255}
		} else {
			[]u8{}
		}
		res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
			rgba: rgba, width: w, height: h, selection: batch_mask, ops: [item]
		})
		assert !res.error_reason.to_lower().contains('unknown'), '${spec.op} rejected as unknown: ${res.error_reason}'
		assert res.ok, '${spec.op} failed in execute_image_ops_batch: ${res.error_reason}'
	}

	// 4. Every op referenced by runQuickOp([{ op: '...' }]) / pcRunOp([{ op: '...' }]) in web/admin/js/**/*.js is in schema.
	mut js_files := os.walk_ext(os.join_path(@VMODROOT, 'web', 'admin', 'js'), '.js')
	js_files.sort()
	assert js_files.len > 0, 'no admin js modules found under web/admin/js'
	mut js_parts := []string{cap: js_files.len}
	for jf in js_files {
		js_parts << os.read_file(jf) or { panic('failed reading ${jf}: ${err}') }
	}
	js_ops := ops_extract_admin_js_op_names(js_parts.join('\n'))
	assert js_ops.len > 0, 'expected to extract op names from web/admin/js/**/*.js'
	for op_name in js_ops {
		assert op_name in schema_set, 'web/admin/js quick/pc op missing from canonical schema: ${op_name}'
	}
}

fn test_image_ops_liquify_pixel_radius_normalization() {
	w, h := 256, 256
	rgba := ops_make_test_rgba(w, h)
	r_px := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{
				op: 'xform.liquify'
				mode: 'pinch'
				params: { 'cx': 0.5, 'cy': 0.5, 'radius': 64.0, 'strength': 0.5 }
			},
		]
	})
	r_frac := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{
				op: 'xform.liquify'
				mode: 'pinch'
				params: { 'cx': 0.5, 'cy': 0.5, 'radius': 0.25, 'strength': 0.5 }
			},
		]
	})
	r_max := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{
				op: 'xform.liquify'
				mode: 'pinch'
				params: { 'cx': 0.5, 'cy': 0.5, 'radius': 0.6, 'strength': 0.5 }
			},
		]
	})
	assert r_px.ok, 'pixel-radius liquify failed: ${r_px.error_reason}'
	assert r_frac.ok, 'fraction-radius liquify failed: ${r_frac.error_reason}'
	assert r_max.ok, 'max-radius liquify failed: ${r_max.error_reason}'
	assert ops_pixel_diff_count(r_px.rgba, r_frac.rgba) == 0, 'radius=64 on 256x256 must match radius=0.25'
	assert ops_pixel_diff_count(r_px.rgba, r_max.rgba) > 0, 'radius=64 on 256x256 must not clamp to max 0.6'
}

fn test_image_ops_sel_shape_circle_uses_r_param() {
	mut found_r := false
	for spec in ops.canonical_image_op_schemas() {
		if spec.op == 'sel.shape' {
			found_r = 'r' in spec.numeric_params
			break
		}
	}
	assert found_r, 'sel.shape numeric_params must include r'

	w, h := 100, 100
	rgba := ops_make_test_rgba(w, h)
	res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			ops.ImageOpItem{
				op: 'sel.shape'
				mode: 'circle'
				params: { 'cx': 0.5, 'cy': 0.5, 'r': 0.15 }
			},
		]
	})
	assert res.ok, 'sel.shape circle with r=0.15 failed: ${res.error_reason}'
	assert res.selection_active
	assert res.selection_coverage > 0.05 && res.selection_coverage < 0.10, 'expected coverage near pi*0.15^2=0.0707, got ${res.selection_coverage}'
}

fn test_image_ops_parse_flat_f32_array_rejects_non_numeric() {
	for bad_json in ['[{"x":0.1,"y":0.2}]', '["bad"]', '[[0.1,"bad"]]'] {
		raw := json2.decode[json2.Any](bad_json) or { panic(err) }
		if _ := image_agent.parse_flat_f32_array(raw) {
			assert false, 'parse_flat_f32_array must reject non-numeric input: ${bad_json}'
		}
	}
	ok_raw := json2.decode[json2.Any]('[[0.1,0.2],[0.3,0.4]]') or { panic(err) }
	ok_arr := image_agent.parse_flat_f32_array(ok_raw) or { panic(err) }
	assert ok_arr.len == 4
}

fn test_image_ops_parse_color4_strict_hex_and_args_params_contract() {
	// Strict hex validation rejects non-hex characters instead of silently yielding 0/black.
	for bad in ['"#zzzzzz"', '"#12345g"', '"#123456zz"', '"12345"'] {
		raw := json2.decode[json2.Any](bad) or { panic(err) }
		if _ := image_agent.parse_color4_any(raw, [f32(255), 255, 255, 255]!) {
			assert false, 'parse_color4_any must reject invalid hex ${bad}'
		}
	}
	ok_c := image_agent.parse_color4_any(json2.decode[json2.Any]('"#ff0a1080"') or { panic(err) },
		[f32(0), 0, 0, 0]!) or { panic(err) }
	assert ok_c[0] == 255.0 && ok_c[1] == 10.0 && ok_c[2] == 16.0 && ok_c[3] == 128.0

	// parse_image_op_item accepts both params and args (params wins on key conflict),
	// and rejects malformed non-object params/args bags.
	both := json2.decode[json2.Any]('{"op":"tone.hsl","params":{"saturation":0.5},"args":{"saturation":-0.5,"hue":20}}') or {
		panic(err)
	}
	item := parse_image_op_item(both, 64, 64) or { panic(err) }
	assert item.params['saturation'] == 0.5
	assert item.params['hue'] == 20.0
	for bad_bag in ['{"op":"tone.hsl","params":[1,2]}', '{"op":"tone.hsl","args":"bad"}'] {
		raw := json2.decode[json2.Any](bad_bag) or { panic(err) }
		if _ := parse_image_op_item(raw, 64, 64) {
			assert false, 'parse_image_op_item must reject non-object bag: ${bad_bag}'
		}
	}
}

fn test_image_ops_color_bounds_and_non_finite_rejection() {
	// color array components must be within [0, 255].
	for bad_c in ['[-1,0,0]', '[0,256,0]', '[0,0,0,300]'] {
		raw := json2.decode[json2.Any](bad_c) or { panic(err) }
		if _ := image_agent.parse_color4_any(raw, [f32(255), 255, 255, 255]!) {
			assert false, 'parse_color4_any must reject out-of-range color ${bad_c}'
		}
	}
	// Non-finite numbers in params, args, top-level scalars, and flat f32 arrays fail closed.
	nan_f := json2.Any(math.nan())
	inf_f := json2.Any(math.inf(1))
	mut pmap := map[string]json2.Any{}
	pmap['saturation'] = nan_f
	mut op_m := map[string]json2.Any{}
	op_m['op'] = json2.Any('tone.hsl')
	op_m['params'] = json2.Any(pmap)
	if _ := parse_image_op_item(json2.Any(op_m), 64, 64) {
		assert false, 'parse_image_op_item must reject NaN param'
	}
	op_m.delete('params')
	op_m['saturation'] = inf_f
	if _ := parse_image_op_item(json2.Any(op_m), 64, 64) {
		assert false, 'parse_image_op_item must reject Inf top-level param'
	}
	if _ := image_agent.parse_flat_f32_array(json2.Any([json2.Any(0.1), nan_f])) {
		assert false, 'parse_flat_f32_array must reject NaN element'
	}
	if _ := image_agent.parse_flat_f32_array(json2.Any([json2.Any(inf_f)])) {
		assert false, 'parse_flat_f32_array must reject Inf element'
	}
	// try_neural_subject_mask_with_ctx fails closed on expired deadline and stale epoch.
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})
	rgba := []u8{len: 4 * 4 * 4}
	if _ := try_neural_subject_mask_with_ctx(mut irh, rgba, 4, 4, time.sys_mono_now() - 1, get_image_interrupt_epoch(mut irh)) {
		assert false, 'must fail on expired deadline'
	}
	if _ := try_neural_subject_mask_with_ctx(mut irh, rgba, 4, 4, 0, get_image_interrupt_epoch(mut irh) + 1) {
		assert false, 'must fail on stale interrupt epoch'
	}
}

fn test_depth_map_to_subject_mask_adaptive_threshold() {
	w, h := 10, 10
	// Flat bright depth map (200 everywhere) must not select the whole image.
	flat_bright := []u8{len: w * h, init: u8(200)}
	m_flat_b := depth_map_to_subject_mask(flat_bright, 1, w, h)
	assert m_flat_b.len == w * h && m_flat_b.all(it == 0)

	// Flat dark depth map (20 everywhere) must select nothing.
	flat_dark := []u8{len: w * h, init: u8(20)}
	m_flat_d := depth_map_to_subject_mask(flat_dark, 1, w, h)
	assert m_flat_d.len == w * h && m_flat_d.all(it == 0)

	// Dim foreground (85) against darker background (20) must be selected.
	mut dim_fg := []u8{len: w * h, init: u8(20)}
	for y := 3; y <= 6; y++ {
		for x := 3; x <= 6; x++ {
			dim_fg[y * w + x] = 85
		}
	}
	m_dim := depth_map_to_subject_mask(dim_fg, 1, w, h)
	assert m_dim[4 * w + 4] == 255
	assert m_dim[0] == 0

	// Closer foreground (220) against bright background (120) must isolate foreground only.
	mut bright_bg := []u8{len: w * h, init: u8(120)}
	for y := 3; y <= 6; y++ {
		for x := 3; x <= 6; x++ {
			bright_bg[y * w + x] = 220
		}
	}
	m_bright := depth_map_to_subject_mask(bright_bg, 1, w, h)
	assert m_bright[4 * w + 4] == 255
	assert m_bright[0] == 0
}

fn test_image_ops_params_args_precedence_rgb_and_color4() {
	// 1. 3-digit hex expands each nibble cleanly; invalid 3-digit hex fails closed.
	c_white := image_agent.parse_color4_any(json2.decode[json2.Any]('"#fff"') or { panic(err) },
		[f32(0), 0, 0, 0]!) or { panic(err) }
	assert c_white[0] == 255.0 && c_white[1] == 255.0 && c_white[2] == 255.0 && c_white[3] == 255.0
	c_mag := image_agent.parse_color4_any(json2.decode[json2.Any]('"#f0a"') or { panic(err) },
		[f32(0), 0, 0, 0]!) or { panic(err) }
	assert c_mag[0] == 255.0 && c_mag[1] == 0.0 && c_mag[2] == 170.0 && c_mag[3] == 255.0
	if _ := image_agent.parse_color4_any(json2.decode[json2.Any]('"#f0z"') or { panic(err) }, [f32(0), 0, 0, 0]!) {
		assert false, 'invalid 3-digit hex must fail'
	}

	// 2. Normalized float [r,g,b] array auto-scales to 0..255; integer [0,0,0]/[1,0,0] stay unscaled.
	c_norm := image_agent.parse_color4_any(json2.decode[json2.Any]('[0.5, 0.0, 1.0]') or { panic(err) },
		[f32(0), 0, 0, 255]!) or { panic(err) }
	assert math.abs(f64(c_norm[0]) - 127.5) < 1e-3 && c_norm[1] == 0.0 && c_norm[2] == 255.0 && c_norm[3] == 255.0
	c_int := image_agent.parse_color4_any(json2.decode[json2.Any]('[1, 0, 0]') or { panic(err) },
		[f32(0), 0, 0, 255]!) or { panic(err) }
	assert c_int[0] == 1.0 && c_int[1] == 0.0 && c_int[2] == 0.0 && c_int[3] == 255.0

	// 3. parse_image_op_item reads color, color2, points, invert, contiguous with params > args > top-level.
	raw_p := json2.decode[json2.Any]('{"op":"sel.color_range","color":"#000000","invert":false,"contiguous":true,"params":{"color":"#ff2040","color2":"#0f0","points":[0.1,0.2,0.3,0.4],"invert":true,"contiguous":false},"args":{"color":"#00ff00","invert":false}}') or {
		panic(err)
	}
	it_p := parse_image_op_item(raw_p, 64, 64) or { panic(err) }
	assert it_p.color[0] == 255.0 && it_p.color[1] == 32.0 && it_p.color[2] == 64.0 && it_p.color[3] == 255.0
	assert it_p.color2[0] == 0.0 && it_p.color2[1] == 255.0 && it_p.color2[2] == 0.0 && it_p.color2[3] == 255.0
	assert it_p.points.len == 4 && it_p.points[0] == f32(0.1) && it_p.points[3] == f32(0.4)
	assert it_p.invert == true
	assert it_p.contiguous == false

	// 4. args beats top-level when params omits the field.
	raw_a := json2.decode[json2.Any]('{"op":"sel.color_range","color":"#000000","args":{"color":[12,34,56],"invert":true}}') or {
		panic(err)
	}
	it_a := parse_image_op_item(raw_a, 64, 64) or { panic(err) }
	assert it_a.color[0] == 12.0 && it_a.color[1] == 34.0 && it_a.color[2] == 56.0 && it_a.color[3] == 255.0
	assert it_a.invert == true

	// 5. r/g/b (and optional a) numeric keys in params/args/top-level populate color when color is absent.
	raw_rgb := json2.decode[json2.Any]('{"op":"sel.color_range","params":{"r":180,"g":70,"b":90,"tolerance":0.15}}') or {
		panic(err)
	}
	it_rgb := parse_image_op_item(raw_rgb, 64, 64) or { panic(err) }
	assert it_rgb.color[0] == 180.0 && it_rgb.color[1] == 70.0 && it_rgb.color[2] == 90.0 && it_rgb.color[3] == 255.0
	assert it_rgb.params['tolerance'] == 0.15

	raw_rgba := json2.decode[json2.Any]('{"op":"sel.color_range","args":{"r":10,"g":20,"b":30,"a":128}}') or {
		panic(err)
	}
	it_rgba := parse_image_op_item(raw_rgba, 64, 64) or { panic(err) }
	assert it_rgba.color[0] == 10.0 && it_rgba.color[1] == 20.0 && it_rgba.color[2] == 30.0 && it_rgba.color[3] == 128.0
}

fn test_image_ops_mode_and_extended_fields_precedence() {
	// 1. mode inside params and args is preserved (not silently dropped).
	raw_sel := json2.decode[json2.Any]('{"op":"sel.bool","params":{"mode":"union"}}') or {
		panic(err)
	}
	it_sel := parse_image_op_item(raw_sel, 64, 64) or { panic(err) }
	assert it_sel.mode == 'union', 'expected mode=union, got ${it_sel.mode}'

	raw_flip := json2.decode[json2.Any]('{"op":"xform.basic","args":{"mode":"horizontal"}}') or {
		panic(err)
	}
	it_flip := parse_image_op_item(raw_flip, 64, 64) or { panic(err) }
	assert it_flip.mode == 'horizontal', 'expected mode=horizontal, got ${it_flip.mode}'

	// 2. Extended fields (mode, strokes, stops, curve_r/g/b, use_selection) obey params > args > top-level.
	raw_p := json2.decode[json2.Any]('{"op":"tone.curves","mode":"top","strokes":[1,1],"stops":[0.9],"curve_r":[0.1,0.1],"curve_g":[0.2,0.2],"curve_b":[0.3,0.3],"use_selection":true,"args":{"mode":"args","strokes":[2,2],"stops":[0.5],"curve_r":[0.4,0.4],"curve_g":[0.5,0.5],"curve_b":[0.6,0.6],"use_selection":true},"params":{"mode":"params","strokes":[0.1,0.2,0.3,0.4],"stops":[0.0,0.5,1.0],"curve_r":[0.0,0.25,1.0,1.0],"curve_g":[0.0,0.5,1.0,1.0],"curve_b":[0.0,0.75,1.0,1.0],"use_selection":false}}') or {
		panic(err)
	}
	it_p := parse_image_op_item(raw_p, 64, 64) or { panic(err) }
	assert it_p.mode == 'params'
	assert it_p.strokes == [f32(0.1), 0.2, 0.3, 0.4]
	assert it_p.stops == [f32(0.0), 0.5, 1.0]
	assert it_p.curve_r == [f32(0.0), 0.25, 1.0, 1.0]
	assert it_p.curve_g == [f32(0.0), 0.5, 1.0, 1.0]
	assert it_p.curve_b == [f32(0.0), 0.75, 1.0, 1.0]
	assert it_p.use_selection == false

	raw_a := json2.decode[json2.Any]('{"op":"tone.curves","mode":"top","strokes":[1,1],"stops":[0.9],"curve_r":[0.1,0.1],"curve_g":[0.2,0.2],"curve_b":[0.3,0.3],"use_selection":true,"args":{"mode":"args","strokes":[0.2,0.4],"stops":[0.25,0.75],"curve_r":[0.0,0.3],"curve_g":[0.0,0.6],"curve_b":[0.0,0.9],"use_selection":false}}') or {
		panic(err)
	}
	it_a := parse_image_op_item(raw_a, 64, 64) or { panic(err) }
	assert it_a.mode == 'args'
	assert it_a.strokes == [f32(0.2), 0.4]
	assert it_a.stops == [f32(0.25), 0.75]
	assert it_a.curve_r == [f32(0.0), 0.3]
	assert it_a.curve_g == [f32(0.0), 0.6]
	assert it_a.curve_b == [f32(0.0), 0.9]
	assert it_a.use_selection == false

	// 3. Top-level fallback still works when neither params nor args provides the field.
	raw_t := json2.decode[json2.Any]('{"op":"tone.curves","mode":"top","strokes":[0.5,0.6],"stops":[0.2],"curve_r":[0.1,0.9],"curve_g":[0.2,0.8],"curve_b":[0.3,0.7],"use_selection":false}') or {
		panic(err)
	}
	it_t := parse_image_op_item(raw_t, 64, 64) or { panic(err) }
	assert it_t.mode == 'top'
	assert it_t.strokes == [f32(0.5), 0.6]
	assert it_t.stops == [f32(0.2)]
	assert it_t.curve_r == [f32(0.1), 0.9]
	assert it_t.curve_g == [f32(0.2), 0.8]
	assert it_t.curve_b == [f32(0.3), 0.7]
	assert it_t.use_selection == false
}

fn test_image_routes_wave5_pub_fn_coverage() {
	// lookup_image_model_arch returns empty on empty/unknown without engine.
	assert lookup_image_model_arch('') == ''

	// has_allowed_asset_ext allowlist check.
	assert has_allowed_asset_ext('model.safetensors')
	assert has_allowed_asset_ext('weights.PT')
	assert has_allowed_asset_ext('meta.json')
	assert has_allowed_asset_ext('adapter.bin')
	assert !has_allowed_asset_ext('evil.sh')

	// new_image_server_state + resolve_asset_dir_locked + format_assets_inventory_json.
	mut st := new_image_server_state()
	st.models_dir = '/tmp/es_models_probe'
	assert resolve_asset_dir_locked(st, 'model') == '/tmp/es_models_probe'
	assert resolve_asset_dir_locked(st, 'unknown_kind') == ''
	inv := format_assets_inventory_json(st)
	assert inv.contains('"models"')

	// set_image_gen_timeout_ms enforces positive upper bound.
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})
	set_image_gen_timeout_ms(mut irh, 5000) or { panic(err) }
	assert get_image_gen_timeout_ms(mut irh) == 5000
	if _ := set_image_gen_timeout_ms(mut irh, 0) {
		assert false, 'zero timeout must be rejected'
	}

	// handle_image_ops_with_state rejects invalid JSON fail-closed.
	code, body := handle_image_ops_with_state(mut irh, '{bad-json')
	assert code >= 400 && body.contains('"ok":false')

	// try_neural_subject_mask returns error gracefully on empty dimensions without neural weights.
	if _ := try_neural_subject_mask(mut irh, []u8{}, 0, 0) {
		assert false, 'zero-dim neural subject mask must fail'
	}

	// parse_a1111_base_request_with_state + parse_openai_image_gen_request_with_state preserve prompt.
	am := json2.decode[json2.Any]('{"prompt":"a red cube","steps":12}') or { panic(err) }.as_map()
	areq := parse_a1111_base_request_with_state(mut irh, am) or { panic(err) }
	assert areq.prompt == 'a red cube' && areq.steps == 12
	om := json2.decode[json2.Any]('{"prompt":"a blue sphere","size":"512x512"}') or { panic(err) }.as_map()
	oreq := parse_openai_image_gen_request_with_state(mut irh, om, 'application/json') or { panic(err) }
	assert oreq.prompt == 'a blue sphere' && oreq.width == 512 && oreq.height == 512
}
