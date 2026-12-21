// Scope: Unit and wire-contract tests for POST /v1/image/ops and diffusion.execute_image_ops_batch.
// Targets: tone.*, fx.*, style.set, sel.*, xform.*, draw.*, transactional rollback, HTTP route JSON.
// Invariants: lock-free execution, fail-closed unknown op with error_op_index, real pixel/mask mutations.
// Roofline: host-side RGBA u8 batch ops + PNG base64 HTTP route round-trip validation.
module server

import config
import diffusion
import encoding.base64
import json2
import kv
import net.http

fn ops_test_handler() (&config.ConfigStore, Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-model' })
	mut pt := kv.new_page_table(32, 256, true, true)
	return cs, new_handler(mut cs, mut pt, ServerOptions{})
}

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
	raw := diffusion.encode_png(ops_make_test_rgba(w, h), w, h, 4) or { panic(err) }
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

	r_lvl := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [diffusion.ImageOpItem{ op: 'tone.levels', params: { 'in_black': 0.1, 'in_white': 0.9, 'gamma': 1.4 } }]
	})
	assert r_lvl.ok, 'tone.levels failed: ${r_lvl.error_reason}'
	assert r_lvl.applied_count == 1 && ops_pixel_diff_count(rgba, r_lvl.rgba) > 0

	r_crv := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [diffusion.ImageOpItem{ op: 'tone.curves', points: [f32(0.0), 0.0, 0.5, 0.75, 1.0, 1.0] }]
	})
	assert r_crv.ok, 'tone.curves failed: ${r_crv.error_reason}'
	assert ops_pixel_diff_count(rgba, r_crv.rgba) > 0

	r_chain := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			diffusion.ImageOpItem{ op: 'tone.white_balance', params: { 'temp': 0.35, 'tint': -0.2 } },
			diffusion.ImageOpItem{ op: 'tone.balance', params: { 'exposure': 0.3, 'contrast': 1.2 } },
			diffusion.ImageOpItem{ op: 'tone.hsl', params: { 'hue': 20.0, 'saturation': 1.25 } },
			diffusion.ImageOpItem{ op: 'tone.shadow_highlight', params: { 'shadows': 0.25, 'highlights': -0.2 } },
			diffusion.ImageOpItem{ op: 'tone.colorize', params: { 'hue': 210.0, 'saturation': 0.6 } },
			diffusion.ImageOpItem{ op: 'tone.gradient_map', color: [f32(10.0), 20.0, 60.0, 255.0]!, color2: [f32(240.0), 220.0, 120.0, 255.0]! },
			diffusion.ImageOpItem{ op: 'tone.quantize', params: { 'levels': 6.0 } },
			diffusion.ImageOpItem{ op: 'tone.desaturate', mode: 'luma' },
			diffusion.ImageOpItem{ op: 'tone.auto_balance' },
		]
	})
	assert r_chain.ok, 'tone chain failed: ${r_chain.error_reason}'
	assert r_chain.applied_count == 9 && ops_pixel_diff_count(rgba, r_chain.rgba) > 0
}

fn test_image_ops_fx_and_style_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)
	res := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			diffusion.ImageOpItem{ op: 'fx.sharpen', params: { 'radius': 1.5, 'amount': 1.2 } },
			diffusion.ImageOpItem{ op: 'fx.blur', mode: 'gaussian', params: { 'radius': 2.0 } },
			diffusion.ImageOpItem{ op: 'fx.blur', mode: 'motion', params: { 'radius': 3.0, 'angle_deg': 45.0 } },
			diffusion.ImageOpItem{ op: 'fx.blur', mode: 'surface', params: { 'radius': 2.0, 'threshold': 20.0 } },
			diffusion.ImageOpItem{ op: 'fx.vignette', params: { 'amount': 0.6 } },
			diffusion.ImageOpItem{ op: 'fx.grain', params: { 'amount': 0.15, 'seed': 7.0 } },
			diffusion.ImageOpItem{ op: 'fx.pixelate', params: { 'cell_size': 4.0 } },
			diffusion.ImageOpItem{ op: 'style.set', mode: 'drop_shadow', color: [f32(0.0), 0.0, 0.0, 255.0]!, params: { 'offset_x': 2.0, 'offset_y': 2.0, 'radius': 2.0 } },
		]
	})
	assert res.ok, 'fx/style chain failed: ${res.error_reason}'
	assert res.applied_count == 8 && ops_pixel_diff_count(rgba, res.rgba) > 0
}

fn test_image_ops_selection_and_xform_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)

	r_sel := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			diffusion.ImageOpItem{ op: 'sel.shape', mode: 'rect', params: { 'x': 0.25, 'y': 0.25, 'w': 0.5, 'h': 0.5 } },
			diffusion.ImageOpItem{ op: 'sel.modify', mode: 'grow', params: { 'radius': 1.0 } },
			diffusion.ImageOpItem{ op: 'sel.modify', mode: 'invert' },
		]
	})
	assert r_sel.ok, 'sel.shape+modify failed: ${r_sel.error_reason}'
	assert r_sel.selection_active && r_sel.selection_coverage > 0.1 && r_sel.selection_coverage < 0.99

	r_wand := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [diffusion.ImageOpItem{ op: 'sel.wand', params: { 'x': 0.5, 'y': 0.5, 'tolerance': 15.0 } }]
	})
	assert r_wand.ok && r_wand.selection_active
	assert r_wand.selection_bbox[2] == 12 && r_wand.selection_bbox[3] == 12

	r_xform := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			diffusion.ImageOpItem{ op: 'xform.perspective', points: [f32(0.05), 0.0, 0.95, 0.0, 1.0, 1.0, 0.0, 1.0] },
			diffusion.ImageOpItem{ op: 'xform.liquify', mode: 'push', params: { 'cx': 0.5, 'cy': 0.5, 'dx': 0.1, 'dy': 0.05, 'radius': 0.25, 'strength': 0.7 } },
			diffusion.ImageOpItem{ op: 'xform.crop', params: { 'x': 0.0, 'y': 0.0, 'w': 0.5, 'h': 0.5 } },
		]
	})
	assert r_xform.ok && r_xform.width == 12 && r_xform.height == 12
}

fn test_image_ops_draw_family() {
	w, h := 24, 24
	rgba := ops_make_test_rgba(w, h)
	res := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba: rgba, width: w, height: h
		ops: [
			diffusion.ImageOpItem{ op: 'draw.fill', mode: 'flood', color: [f32(255.0), 200.0, 0.0, 255.0]!, params: { 'x': 0.5, 'y': 0.5, 'tolerance': 15.0 } },
			diffusion.ImageOpItem{ op: 'draw.gradient', mode: 'linear', color: [f32(20.0), 40.0, 80.0, 255.0]!, color2: [f32(220.0), 180.0, 40.0, 255.0]!, params: { 'opacity': 0.35 } },
			diffusion.ImageOpItem{ op: 'draw.stroke', mode: 'brush', color: [f32(10.0), 240.0, 30.0, 255.0]!, points: [f32(0.1), 0.1, 0.4, 0.4], params: { 'radius': 2.0 } },
			diffusion.ImageOpItem{ op: 'draw.clone', points: [f32(0.75), 0.75], params: { 'src_x': 0.25, 'src_y': 0.25, 'radius': 3.0 } },
			diffusion.ImageOpItem{ op: 'draw.heal', points: [f32(0.6), 0.6], params: { 'src_x': 0.2, 'src_y': 0.2, 'radius': 3.0 } },
			diffusion.ImageOpItem{ op: 'draw.dodge_burn', mode: 'dodge', points: [f32(0.3), 0.7], params: { 'radius': 3.0, 'exposure': 0.5 } },
		]
	})
	assert res.ok, 'draw chain failed: ${res.error_reason}'
	assert res.applied_count == 6 && ops_pixel_diff_count(rgba, res.rgba) > 0
}

fn test_image_ops_http_route_and_transactional_rollback() {
	_, mut h := ops_test_handler()
	png_b64 := ops_make_test_png_b64(24, 24)

	assert h.handle(http.Request{ method: .get, url: '/v1/image/ops' }).status_code == 405

	body_ok := '{"image_b64":"${png_b64}","ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}},{"op":"tone.levels","params":{"gamma":1.3}},{"op":"fx.vignette","params":{"amount":0.4}}]}'
	r_ok := h.handle(http.Request{ method: .post, url: '/v1/image/ops', data: body_ok })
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

	// Direct handle_image_ops call covers pub fn contract and invalid JSON fail-closed path.
	bad_code, bad_json := handle_image_ops('{not-json')
	assert bad_code == 400 && bad_json.contains('"ok":false')

	// Fail-closed unknown op at index 1 returns HTTP 400 with exact error_op_index.
	body_bad := '{"image_b64":"${png_b64}","ops":[{"op":"tone.levels","params":{"gamma":1.2}},{"op":"bogus.unknown_op"}]}'
	r_bad := h.handle(http.Request{ method: .post, url: '/v1/image/ops', data: body_bad })
	assert r_bad.status_code == 400, 'expected 400, got ${r_bad.status_code}: ${r_bad.body}'
	m_bad := (json2.decode[json2.Any](r_bad.body) or { panic(err) }).as_map()
	assert (m_bad['ok'] or { panic('missing ok') }).bool() == false
	assert (m_bad['error_op_index'] or { panic('missing error_op_index') }).int() == 1
	assert (m_bad['op'] or { panic('missing op') }).str() == 'bogus.unknown_op'
	assert (m_bad['reason'] or { panic('missing reason') }).str().contains('unknown')
}
