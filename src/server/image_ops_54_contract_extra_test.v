// Scope: Cross-surface params/args parity, route auth/error payloads, transactional batch failure semantics, and transform pixel/mask oracles for the canonical image ops surface.
// Targets: /v1/image/ops, /v1/image/agent/commit, /v1/image/agent/skills, image_ops_routes handlers, diffusion.execute_image_ops_batch, canonical op schemas, substrate.required_scope_for_route.
// Invariants: nested/top-level/args param encodings produce identical pixels/selections; auth denies read/unauth requests with exact status/payloads; failed batches stage no partial output; transform oracles match independent mirror/crop/swirl geometry.
// Bounds: exact rgba/selection equality and status/error payload assertions; failed batches stage zero pixels.
// Roofline: CPU host-side image ops/tool calls on 64x64 fixtures; wall-clock bounded by unit test timeout.
module server

import config
import diffusion
import encoding.base64
import json2
import kv
import math
import net.http
import os
import substrate

const x54_w = 64
const x54_h = 64

fn x54_textured_rgba() []u8 {
	mut rgba := []u8{len: x54_w * x54_h * 4}
	for y := 0; y < x54_h; y++ {
		for x := 0; x < x54_w; x++ {
			off := (y * x54_w + x) * 4
			// Uniform transparent dark frame for style.set alpha edges & sel.subject flood-fill.
			if x < 6 || x >= x54_w - 6 || y < 6 || y >= x54_h - 6 {
				rgba[off] = 16
				rgba[off + 1] = 20
				rgba[off + 2] = 26
				rgba[off + 3] = 0
				continue
			}
			// Rich gradient + checkerboard texture + diagonal stripe + color patches.
			mut r := 35 + (x * 190) / x54_w
			mut g := 30 + (y * 180) / x54_h
			mut b := 210 - ((x + y) * 140) / (x54_w + x54_h)
			if ((x / 4) + (y / 4)) % 2 == 0 {
				r = if r + 32 > 255 { 255 } else { r + 32 }
				b = if b - 28 < 0 { 0 } else { b - 28 }
			}
			if (x - y) % 9 == 0 {
				g = if g + 45 > 255 { 255 } else { g + 45 }
			}
			dx := x - 32
			dy := y - 32
			if dx * dx + dy * dy <= 14 * 14 {
				// Distinct bright warm center object for sel.subject / sel.color_range / draw.clone.
				r = 225 - (dx * dx + dy * dy) / 4
				g = 120 + (dy + 14) * 3
				b = 45 + (dx + 14) * 2
			}
			mut a := 255
			if x >= 10 && x < 22 && y >= 10 && y < 22 {
				// Semi-transparent patch so comp.over_linear blends foreground over background.
				a = 140
			}
			rgba[off] = u8(if r < 0 {
				0
			} else if r > 255 {
				255
			} else {
				r
			})
			rgba[off + 1] = u8(if g < 0 {
				0
			} else if g > 255 {
				255
			} else {
				g
			})
			rgba[off + 2] = u8(if b < 0 {
				0
			} else if b > 255 {
				255
			} else {
				b
			})
			rgba[off + 3] = u8(a)
		}
	}
	return rgba
}

fn x54_ref_rgba() []u8 {
	mut rgba := []u8{len: x54_w * x54_h * 4}
	for y := 0; y < x54_h; y++ {
		for x := 0; x < x54_w; x++ {
			off := (y * x54_w + x) * 4
			rgba[off] = u8(220 - (y * 160) / x54_h)
			rgba[off + 1] = u8(40 + (x * 180) / x54_w)
			rgba[off + 2] = u8(200 - (x * 120) / x54_w)
			rgba[off + 3] = 255
		}
	}
	return rgba
}

fn x54_center_sel() []u8 {
	mut sel := []u8{len: x54_w * x54_h}
	for y := 16; y < 48; y++ {
		for x := 16; x < 48; x++ {
			sel[y * x54_w + x] = 255
		}
	}
	return sel
}

fn x54_empty_sel() []u8 {
	return []u8{len: x54_w * x54_h}
}

fn x54_encode_rgba_b64(rgba []u8) string {
	png := diffusion.encode_png(rgba, x54_w, x54_h, 4) or { panic(err) }
	return base64.encode(png)
}

fn x54_parse_nested(raw_json string) !diffusion.ImageOpItem {
	val := json2.decode[json2.Any](raw_json)!
	return parse_image_op_item(val, x54_w, x54_h)
}

fn x54_mean_rgb_diff(a []u8, b []u8) f64 {
	if a.len != b.len || a.len == 0 {
		return -1.0
	}
	n := a.len / 4
	mut sum := i64(0)
	for i := 0; i < n; i++ {
		off := i * 4
		dr := int(a[off]) - int(b[off])
		dg := int(a[off + 1]) - int(b[off + 1])
		db := int(a[off + 2]) - int(b[off + 2])
		sum += i64(if dr < 0 { -dr } else { dr }) + i64(if dg < 0 { -dg } else { dg }) +
			i64(if db < 0 { -db } else { db })
	}
	return f64(sum) / f64(i64(n) * 3)
}

fn x54_x54_mean_rgb_diff_rect(a []u8, b []u8, x0 int, y0 int, x1 int, y1 int) f64 {
	mut sum := i64(0)
	mut cnt := i64(0)
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			off := (y * x54_w + x) * 4
			sum += i64(math.abs(int(a[off]) - int(b[off]))) +
				i64(math.abs(int(a[off + 1]) - int(b[off + 1]))) +
				i64(math.abs(int(a[off + 2]) - int(b[off + 2])))
			cnt += 3
		}
	}
	return if cnt > 0 { f64(sum) / f64(cnt) } else { 0.0 }
}

fn x54_count_diff(a []u8, b []u8) int {
	if a.len != b.len {
		return -1
	}
	mut cnt := 0
	for i := 0; i < a.len; i++ {
		if a[i] != b[i] {
			cnt++
		}
	}
	return cnt
}

fn x54_run_single(src []u8, sel []u8, item diffusion.ImageOpItem) diffusion.ImageOpBatchResult {
	return diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba:      src
		width:     x54_w
		height:    x54_h
		selection: sel
		ops:       [item]
	})
}

fn x54_json_equal(a json2.Any, b json2.Any) bool {
	if a is map[string]json2.Any {
		if b !is map[string]json2.Any {
			return false
		}
		am := a.as_map()
		bm := b.as_map()
		if am.len != bm.len {
			return false
		}
		for k, av in am {
			if k !in bm {
				return false
			}
			if !x54_json_equal(av, bm[k] or { json2.Any('') }) {
				return false
			}
		}
		return true
	}
	if a is []json2.Any {
		if b !is []json2.Any {
			return false
		}
		aa := a.as_array()
		ba := b.as_array()
		if aa.len != ba.len {
			return false
		}
		for i, av in aa {
			if !x54_json_equal(av, ba[i]) {
				return false
			}
		}
		return true
	}
	if a is bool {
		if b !is bool {
			return false
		}
		return a.bool() == b.bool()
	}
	if a is string {
		if b !is string {
			return false
		}
		return a.str() == b.str()
	}
	if json_is_numeric(a) && json_is_numeric(b) {
		return math.abs(a.f64() - b.f64()) < 1e-9
	}
	if a is json2.Null {
		return b is json2.Null
	}
	return false
}

fn test_server_ops_cross_surface_params_args_pixel_parity() {
	src := x54_textured_rgba()
	center_sel := x54_center_sel()
	ref_b64 := x54_encode_rgba_b64(x54_ref_rgba())
	triples := [
		[
			'{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.9,"gamma":1.4}}',
			'{"op":"tone.levels","in_black":0.1,"in_white":0.9,"gamma":1.4}',
			'{"op":"tone.levels","args":{"in_black":0.1,"in_white":0.9,"gamma":1.4}}',
		],
		[
			'{"op":"tone.curves","params":{"points":[0.0,0.0,0.5,0.75,1.0,1.0]}}',
			'{"op":"tone.curves","points":[0.0,0.0,0.5,0.75,1.0,1.0]}',
			'{"op":"tone.curves","args":{"points":[0.0,0.0,0.5,0.75,1.0,1.0]}}',
		],
		[
			'{"op":"tone.desaturate","params":{"mode":"luma"}}',
			'{"op":"tone.desaturate","mode":"luma"}',
			'{"op":"tone.desaturate","args":{"mode":"luma"}}',
		],
		[
			'{"op":"fx.blur","params":{"mode":"gaussian","radius":2.0}}',
			'{"op":"fx.blur","mode":"gaussian","radius":2.0}',
			'{"op":"fx.blur","args":{"mode":"gaussian","radius":2.0}}',
		],
		[
			'{"op":"style.set","params":{"mode":"drop_shadow","color":"#112233","offset_x":2.0,"offset_y":2.0,"radius":2.0}}',
			'{"op":"style.set","mode":"drop_shadow","color":"#112233","offset_x":2.0,"offset_y":2.0,"radius":2.0}',
			'{"op":"style.set","args":{"mode":"drop_shadow","color":"#112233","offset_x":2.0,"offset_y":2.0,"radius":2.0}}',
		],
		[
			'{"op":"draw.gradient","params":{"mode":"linear","color":"#112233","color2":"#aabbcc","opacity":0.5}}',
			'{"op":"draw.gradient","mode":"linear","color":"#112233","color2":"#aabbcc","opacity":0.5}',
			'{"op":"draw.gradient","args":{"mode":"linear","color":"#112233","color2":"#aabbcc","opacity":0.5}}',
		],
		[
			'{"op":"sel.shape","params":{"mode":"rect","x":0.25,"y":0.25,"w":0.5,"h":0.5}}',
			'{"op":"sel.shape","mode":"rect","x":0.25,"y":0.25,"w":0.5,"h":0.5}',
			'{"op":"sel.shape","args":{"mode":"rect","x":0.25,"y":0.25,"w":0.5,"h":0.5}}',
		],
		[
			'{"op":"xform.basic","params":{"mode":"flip_h"}}',
			'{"op":"xform.basic","mode":"flip_h"}',
			'{"op":"xform.basic","args":{"mode":"flip_h"}}',
		],
		[
			'{"op":"comp.over_linear","params":{"color2":"#22aa66","mask_b_b64":"${ref_b64}"}}',
			'{"op":"comp.over_linear","color2":"#22aa66","mask_b_b64":"${ref_b64}"}',
			'{"op":"comp.over_linear","args":{"color2":"#22aa66","mask_b_b64":"${ref_b64}"}}',
		],
		[
			'{"op":"comp.freq_color_lock","params":{"levels":3,"mask_b_b64":"${ref_b64}"}}',
			'{"op":"comp.freq_color_lock","levels":3,"mask_b_b64":"${ref_b64}"}',
			'{"op":"comp.freq_color_lock","args":{"levels":3,"mask_b_b64":"${ref_b64}"}}',
		],
	]
	for t in triples {
		a := x54_parse_nested(t[0]) or { panic('${t[0]}: ${err.msg()}') }
		b := x54_parse_nested(t[1]) or { panic('${t[1]}: ${err.msg()}') }
		c := x54_parse_nested(t[2]) or { panic('${t[2]}: ${err.msg()}') }
		assert a.op == b.op && b.op == c.op
		assert a.mode == b.mode && b.mode == c.mode, '${a.op}: mode parity mismatch'
		assert a.params.len == b.params.len && b.params.len == c.params.len, '${a.op}: params count parity mismatch'
		for pk, pv in a.params {
			assert b.params[pk] == pv && c.params[pk] == pv, '${a.op}: param ${pk} parity mismatch'
		}
		assert a.color == b.color && b.color == c.color, '${a.op}: color parity mismatch'
		assert a.color2 == b.color2 && b.color2 == c.color2, '${a.op}: color2 parity mismatch'
		assert a.points == b.points && b.points == c.points, '${a.op}: points parity mismatch'
		assert a.mask_b == b.mask_b && b.mask_b == c.mask_b, '${a.op}: mask_b parity mismatch'
		ra := x54_run_single(src, center_sel, a)
		rb := x54_run_single(src, center_sel, b)
		rc := x54_run_single(src, center_sel, c)
		assert ra.ok && rb.ok && rc.ok, '${a.op}: one surface failed (${ra.error_reason}|${rb.error_reason}|${rc.error_reason})'
		assert ra.rgba == rb.rgba, '${a.op}: params vs top-level pixels differ'
		assert ra.rgba == rc.rgba, '${a.op}: params vs args pixels differ'
		assert ra.selection == rb.selection && rb.selection == rc.selection, '${a.op}: selection parity mismatch'
	}
}

fn x54_assert_route_err(mut h Handler, method http.Method, url string, body string, key string,
	status int, want_reason string, want_idx int, want_op string) {
	mut hdr := http.Header{}
	if key.len > 0 {
		hdr.set(.authorization, 'Bearer ${key}')
	}
	hdr.set(.content_type, 'application/json')
	r := h.handle(http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	})
	assert r.status_code == status, 'expected ${status}, got ${r.status_code}: ${r.body}'
	em := decode_json_object(r.body) or { panic('route error invalid JSON: ${r.body}') }
	assert (em['ok'] or { json2.Any(false) }).bool() == false, 'route error payload ok != false: ${r.body}'
	assert (em['reason'] or { json2.Any('') }).str().contains(want_reason), 'route error reason mismatch: ${r.body}'
	if want_idx != -99 {
		assert (em['error_op_index'] or { json2.Any(0) }).int() == want_idx, 'error_op_index mismatch: ${r.body}'
	}
	if want_op.len > 0 {
		assert (em['op'] or { json2.Any('') }).str() == want_op, 'error op mismatch: ${r.body}'
	}
}

fn test_image_ops_route_auth_and_negative_payloads() {
	mut store := substrate.new_scoped_api_key_store()
	store.register_key('img-read-key', [.read], 'reader')
	store.register_key('img-infer-key', [.inference], 'infer')
	store.register_key('img-admin-key', [.admin], 'admin')
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-model' })
	mut pt := kv.new_page_table(32, 256, true, true)
	mut h := new_handler(mut cs, mut pt, ServerOptions{ scoped_auth: store })
	req := fn (method http.Method, url string, body string, key string) http.Request {
		mut hdr := http.Header{}
		if key.len > 0 {
			hdr.set(.authorization, 'Bearer ${key}')
		}
		hdr.set(.content_type, 'application/json')
		return http.Request{
			method: method
			url:    url
			header: hdr
			data:   body
		}
	}
	src64 := x54_textured_rgba()
	png_b64 := x54_encode_rgba_b64(src64)
	body_ok := '{"image_b64":"${png_b64}","ops":[{"op":"tone.levels","params":{"gamma":1.3}},{"op":"tone.black_white_check_absent_never"}]}'
	body_valid := '{"image_b64":"${png_b64}","ops":[{"op":"tone.levels","params":{"gamma":1.3}},{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.9}}]}'

	// Auth negatives: missing key / bogus key / insufficient scope.
	r_unauth := h.handle(req(.post, '/v1/image/ops', body_valid, ''))
	assert r_unauth.status_code == 401, 'expected 401 unauth, got ${r_unauth.status_code}: ${r_unauth.body}'
	r_bogus := h.handle(req(.post, '/v1/image/ops', body_valid, 'bogus-key'))
	assert r_bogus.status_code == 401, 'expected 401 bogus key, got ${r_bogus.status_code}: ${r_bogus.body}'
	r_read := h.handle(req(.post, '/v1/image/ops', body_valid, 'img-read-key'))
	assert r_read.status_code == 403, 'expected 403 read scope, got ${r_read.status_code}: ${r_read.body}'
	assert r_read.body.contains('insufficient_scope'), 'read-scope denial missing insufficient_scope: ${r_read.body}'

	// Positive response payload contract.
	r_ok := h.handle(req(.post, '/v1/image/ops', body_valid, 'img-infer-key'))
	assert r_ok.status_code == 200, 'expected 200 inference, got ${r_ok.status_code}: ${r_ok.body}'
	m := decode_json_object(r_ok.body) or { panic('invalid 200 payload: ${err.msg()}') }
	assert (m['ok'] or { json2.Any(false) }).bool() == true
	assert (m['width'] or { json2.Any(0) }).int() == x54_w && (m['height'] or { json2.Any(0) }).int() == x54_h
	assert (m['applied_count'] or { json2.Any(0) }).int() == 2
	assert (m['image_b64'] or { json2.Any('') }).str().len > 0
	assert (m['selection_active'] or { json2.Any(false) }).bool() == false
	assert (m['selection_coverage'] or { json2.Any(0.0) }).f64() == 0.0
	assert (m['selection_bbox'] or { json2.Any([]json2.Any{}) }).as_array().len == 4
	assert (m['latency_ms'] or { json2.Any(0.0) }).f64() >= 0.0
	out_px := decode_bounded_image_b64((m['image_b64'] or { json2.Any('') }).str(), 'route_ok_payload') or { panic(err) }
	out_rgba := to_rgba_u8(out_px) or { panic(err) }
	assert out_px.width == x54_w && out_px.height == x54_h
	assert x54_count_diff(src64, out_rgba) > 0, 'route success did not apply pixel-changing ops'

	// Method guard: GET is 405 with error envelope code=method_not_allowed.
	r_get := h.handle(req(.get, '/v1/image/ops', '', 'img-admin-key'))
	assert r_get.status_code == 405
	gm := decode_json_object(r_get.body) or { panic(err) }
	g_err := (gm['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (g_err['code'] or { json2.Any('') }).str() == 'method_not_allowed'
	assert (g_err['type'] or { json2.Any('') }).str() == 'invalid_request_error'
	assert (g_err['message'] or { json2.Any('') }).str().contains('POST required')

	// Route-level error payloads (flat ok=false shape from handle_image_ops).
	x54_assert_route_err(mut h, .post, '/v1/image/ops', '{not-json', 'img-infer-key',
		400, 'Invalid JSON body', -1, '')
	x54_assert_route_err(mut h, .post, '/v1/image/ops', '{"image_b64":"${png_b64}"}',
		'img-infer-key', 400, 'Missing "ops" array', -1, '')
	x54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":"nope"}', 'img-infer-key', 400, 'must be a JSON array', -1, '')
	x54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":[{"op":"bogus.unknown_op"}]}', 'img-infer-key',
		400, 'unknown', 0, 'bogus.unknown_op')
	x54_assert_route_err(mut h, .post, '/v1/image/ops', body_ok, 'img-infer-key',
		400, 'unknown', 1, 'tone.black_white_check_absent_never')
	x54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"not-a-png","ops":[]}', 'img-infer-key', 400,
		'invalid base64 image data', -1, '')
	x54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","selection_b64":"not-a-mask","ops":[]}', 'img-infer-key',
		400, 'invalid base64', -1, '')

	// > image_ops_max_ops items must be rejected fail-closed with the documented cap.
	mut many := []string{}
	for i := 0; i < 65; i++ {
		many << '{"op":"tone.levels","params":{"gamma":1.1}}'
	}
	x54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":[${many.join(',')}]}', 'img-infer-key',
		400, 'exceeds max 64', -1, '')

	// Exec-time failure (parse ok, exec rejects) maps to 400 with exact op fields.
	x54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":[{"op":"tone.desaturate","params":{"mode":"bogus"}}]}',
		'img-infer-key', 400, 'unsupported', 0, 'tone.desaturate')

	// /v1/image/agent/commit scope + payload contract and method guard.
	c_unauth := h.handle(req(.post, '/v1/image/agent/commit', '{}', ''))
	assert c_unauth.status_code == 401, 'commit unauth expected 401, got ${c_unauth.status_code}'
	c_read := h.handle(req(.post, '/v1/image/agent/commit', '{}', 'img-read-key'))
	assert c_read.status_code == 403, 'commit read scope expected 403, got ${c_read.status_code}'
	c_infer_bad := h.handle(req(.post, '/v1/image/agent/commit', '{not-json', 'img-infer-key'))
	assert c_infer_bad.status_code == 400
	c_infer_bad_map := decode_json_object(c_infer_bad.body) or { panic(err) }
	assert ((c_infer_bad_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_json'
	c_infer_unknown := h.handle(req(.post, '/v1/image/agent/commit',
		'{"action":"bogus_action"}', 'img-infer-key'))
	assert c_infer_unknown.status_code == 400
	c_infer_unknown_map := decode_json_object(c_infer_unknown.body) or { panic(err) }
	assert ((c_infer_unknown_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_action'
	c_missing := h.handle(req(.post, '/v1/image/agent/commit', '{"action":"accept"}',
		'img-infer-key'))
	assert c_missing.status_code == 400
	c_missing_map := decode_json_object(c_missing.body) or { panic(err) }
	assert ((c_missing_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'missing_layer_id'
	c_accept := h.handle(req(.post, '/v1/image/agent/commit',
		'{"action":"accept","layer_id":"S1","kind":"mask"}', 'img-infer-key'))
	assert c_accept.status_code == 200
	c_acc_map := decode_json_object(c_accept.body) or { panic(err) }
	assert (c_acc_map['ok'] or { json2.Any(false) }).bool() == true && (c_acc_map['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (c_acc_map['kind'] or { json2.Any('') }).str() == 'mask' && (c_acc_map['stateless'] or { json2.Any(false) }).bool() == true
	c_reject := h.handle(req(.post, '/v1/image/agent/commit',
		'{"action":"reject","layer_id":"S2"}', 'img-infer-key'))
	assert c_reject.status_code == 200
	c_rej_map := decode_json_object(c_reject.body) or { panic(err) }
	assert (c_rej_map['removed'] or { json2.Any(false) }).bool() == true && (c_rej_map['layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (c_rej_map['kind'] or { json2.Any('') }).str() == 'image' && (c_rej_map['stateless'] or { json2.Any(false) }).bool() == true
	c_revert := h.handle(req(.post, '/v1/image/agent/commit', '{"action":"revert"}',
		'img-infer-key'))
	assert c_revert.status_code == 200
	c_rev_map := decode_json_object(c_revert.body) or { panic(err) }
	assert (c_rev_map['reverted'] or { json2.Any(false) }).bool() == true && (c_rev_map['stateless'] or { json2.Any(false) }).bool() == true
	c_get := h.handle(req(.get, '/v1/image/agent/commit', '', 'img-infer-key'))
	assert c_get.status_code == 405
	c_get_map := decode_json_object(c_get.body) or { panic(err) }
	assert ((c_get_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'method_not_allowed'

	// /v1/image/agent/skills route negative payloads + traversal/id rejection.
	s_get_read := h.handle(req(.get, '/v1/image/agent/skills', '', 'img-read-key'))
	assert s_get_read.status_code == 200, 'skills GET with read key expected 200, got ${s_get_read.status_code}: ${s_get_read.body}'
	s_get_map := decode_json_object(s_get_read.body) or { panic(err) }
	assert (s_get_map['ok'] or { json2.Any(false) }).bool() == true
	assert (s_get_map['skills'] or { json2.Any([]json2.Any{}) }).as_array().len >= 8
	s_post_unauth := h.handle(req(.post, '/v1/image/agent/skills', '{}', ''))
	assert s_post_unauth.status_code == 401
	s_post_read := h.handle(req(.post, '/v1/image/agent/skills', '{}', 'img-read-key'))
	assert s_post_read.status_code == 403
	s_post_badjson := h.handle(req(.post, '/v1/image/agent/skills', '{not-json', 'img-admin-key'))
	assert s_post_badjson.status_code == 400
	s_post_badjson_map := decode_json_object(s_post_badjson.body) or { panic(err) }
	assert ((s_post_badjson_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_json'
	s_post_base := h.handle(req(.post, '/v1/image/agent/skills',
		'{"id":"localized_masked_inpaint","title":"T","summary":"S","body":"B"}', 'img-admin-key'))
	assert s_post_base.status_code == 400
	s_post_base_map := decode_json_object(s_post_base.body) or { panic(err) }
	assert ((s_post_base_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'readonly_base_skill'
	s_delete_wrong_method := h.handle(req(.get, '/v1/image/agent/skills/localized_masked_inpaint',
		'', 'img-admin-key'))
	assert s_delete_wrong_method.status_code == 405
	s_delete_bad_id := h.handle(req(.delete, '/v1/image/agent/skills/BAD%20ID', '', 'img-admin-key'))
	assert s_delete_bad_id.status_code == 400
	s_delete_bad_map := decode_json_object(s_delete_bad_id.body) or { panic(err) }
	assert ((s_delete_bad_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_skill_id'
	s_delete_base := h.handle(req(.delete, '/v1/image/agent/skills/background_swap', '',
		'img-admin-key'))
	assert s_delete_base.status_code == 400
	s_delete_base_map := decode_json_object(s_delete_base.body) or { panic(err) }
	assert ((s_delete_base_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'readonly_base_skill'
	// Traversal-style path must not delete anything and must return an error.
	s_delete_trav := h.handle(req(.delete, '/v1/image/agent/skills/..%2F..%2Fetc', '',
		'img-admin-key'))
	assert s_delete_trav.status_code == 400 || s_delete_trav.status_code == 404
	assert !s_delete_trav.body.contains('"deleted":true')

	// Scope classification parity with the rest of the image edit surface.
	assert substrate.required_scope_for_route('POST', '/v1/image/ops') == .inference
	assert substrate.required_scope_for_route('POST', '/v1/image/agent/edit') == .inference
	assert substrate.required_scope_for_route('POST', '/v1/image/agent/commit') == .inference
	assert substrate.required_scope_for_route('POST', '/v1/image/agent/skills') == .admin
	assert substrate.required_scope_for_route('DELETE', '/v1/image/agent/skills/x') == .admin
}

fn test_server_ops_transactional_batch_and_error_payloads() {
	src := x54_textured_rgba()
	sel := x54_center_sel()
	// Second op fails at execution after the first op would have mutated pixels.
	first := x54_parse_nested('{"op":"tone.levels","params":{"gamma":1.4}}') or { panic(err) }
	body := x54_parse_nested('{"op":"tone.levels","params":{"gamma":1.4}}') or { panic(err) }
	_ = body
	fail := x54_parse_nested('{"op":"tone.desaturate","params":{"mode":"bogus"}}') or { panic(err) }
	res := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba:      src
		width:     x54_w
		height:    x54_h
		selection: sel
		ops:       [first, fail]
	})
	assert !res.ok, 'batch with failing second op must fail closed'
	assert res.error_op_index == 1, 'expected error_op_index=1, got ${res.error_op_index}'
	assert res.error_op == 'tone.desaturate', 'expected error_op=tone.desaturate, got ${res.error_op}'
	assert res.error_reason.contains('unsupported'), 'unexpected error_reason: ${res.error_reason}'
	assert res.rgba.len == 0, 'failed batch must not return partial mutated pixels'
	assert res.applied_count == 0, 'failed batch must report applied_count=0, got ${res.applied_count}'

	// Input validation failures carry exact index -1 and empty op.
	bad_len := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba:   src[..src.len - 4]
		width:  x54_w
		height: x54_h
		ops:    [first]
	})
	assert !bad_len.ok && bad_len.error_op_index == -1 && bad_len.error_op == ''
	assert bad_len.error_reason.contains('buffer length')
	bad_dims := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba:   []u8{}
		width:  0
		height: 0
		ops:    [first]
	})
	assert !bad_dims.ok && bad_dims.error_op_index == -1 && bad_dims.error_op == ''
	assert bad_dims.error_reason.contains('invalid image dimensions')
	bad_sel := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba:      src
		width:     x54_w
		height:    x54_h
		selection: []u8{len: 3}
		ops:       [first]
	})
	assert !bad_sel.ok && bad_sel.error_op_index == -1 && bad_sel.error_reason.contains('selection mask length')

	// Parse-time rejections must carry non-empty, specific reasons.
	parse_bad := [
		['{"op":"nonexistent.op","params":{}}', 'unknown image op'],
		['{"op":"draw.fill","params":{"color":"#zzzzzz"}}', 'invalid hex color'],
		['{"op":"tone.levels","params":{"gamma":"bad"}}', 'finite number'],
		['{"op":"tone.levels","params":"bad"}', 'must be a JSON object'],
		['{"op":"style.clear","params":{}}', 'unknown image op'],
		['"just-a-string"', 'JSON object'],
	]
	for pair in parse_bad {
		val := json2.decode[json2.Any](pair[0]) or { panic('unexpected JSON decode failure for ${pair[0]}: ${err}') }
		if _ := parse_image_op_item(val, x54_w, x54_h) {
			assert false, 'expected parse rejection for ${pair[0]}'
		} else {
			assert err.msg().trim_space().len > 0, 'empty parse error for ${pair[0]}'
			assert err.msg().contains(pair[1]), 'parse error for ${pair[0]} expected to contain "${pair[1]}", got: ${err.msg()}'
		}
	}
}

fn test_server_ops_transform_pixel_oracles_extra() {
	src := x54_textured_rgba()
	center_sel := x54_center_sel()
	empty_sel := x54_empty_sel()
	// Independent mirror oracle for xform.basic flip_h / flip_v.
	flip_h := x54_parse_nested('{"op":"xform.basic","params":{"mode":"flip_h"}}') or { panic(err) }
	fh_res := x54_run_single(src, empty_sel, flip_h)
	assert fh_res.ok, 'flip_h failed: ${fh_res.error_reason}'
	for y := 0; y < x54_h; y++ {
		for x := 0; x < x54_w; x++ {
			oo := (y * x54_w + x) * 4
			si := (y * x54_w + (x54_w - 1 - x)) * 4
			assert fh_res.rgba[oo] == src[si] && fh_res.rgba[oo + 1] == src[si + 1]
				&& fh_res.rgba[oo + 2] == src[si + 2] && fh_res.rgba[oo + 3] == src[si + 3], 'flip_h pixel mismatch at ${x},${y}'
		}
	}
	flip_v := x54_parse_nested('{"op":"xform.basic","params":{"mode":"flip_v"}}') or { panic(err) }
	fv_res := x54_run_single(src, empty_sel, flip_v)
	assert fv_res.ok, 'flip_v failed: ${fv_res.error_reason}'
	for y := 0; y < x54_h; y++ {
		for x := 0; x < x54_w; x++ {
			oo := (y * x54_w + x) * 4
			si := ((x54_h - 1 - y) * x54_w + x) * 4
			assert fv_res.rgba[oo] == src[si] && fv_res.rgba[oo + 1] == src[si + 1]
				&& fv_res.rgba[oo + 2] == src[si + 2] && fv_res.rgba[oo + 3] == src[si + 3], 'flip_v pixel mismatch at ${x},${y}'
		}
	}

	// Identity perspective quad must preserve all pixels (bilinear sampling tolerance).
	pers_id := x54_parse_nested('{"op":"xform.perspective","params":{"points":[0.0,0.0,1.0,0.0,1.0,1.0,0.0,1.0]}}') or { panic(err) }
	pers_res := x54_run_single(src, empty_sel, pers_id)
	assert pers_res.ok, 'identity perspective failed: ${pers_res.error_reason}'
	assert x54_mean_rgb_diff(src, pers_res.rgba) < 2.0, 'identity perspective altered pixels: ${x54_mean_rgb_diff(src, pers_res.rgba)}'
	assert pers_res.width == x54_w && pers_res.height == x54_h

	// Liquify swirl: center warped, far corner and mask untouched outside radius.
	liq := x54_parse_nested('{"op":"xform.liquify","params":{"mode":"swirl","cx":0.5,"cy":0.5,"radius":0.35,"strength":1.2}}') or { panic(err) }
	liq_res := x54_run_single(src, center_sel, liq)
	assert liq_res.ok, 'liquify swirl failed: ${liq_res.error_reason}'
	assert x54_x54_mean_rgb_diff_rect(liq_res.rgba, src, 26, 26, 38, 38) > 2.0, 'liquify swirl did not move center pixels'
	assert x54_x54_mean_rgb_diff_rect(liq_res.rgba, src, 0, 0, 5, 5) < 0.01, 'liquify swirl disturbed far corner'
	assert liq_res.selection[32 * x54_w + 32] > 0, 'liquify must keep warped center selection active'
	assert liq_res.selection[0] == 0, 'liquify must keep far corner selection inactive'

	// Crop oracle: exact sub-rectangle copy + selection crop.
	crop_item := x54_parse_nested('{"op":"xform.crop","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}') or { panic(err) }
	crop_res := x54_run_single(src, center_sel, crop_item)
	assert crop_res.ok, 'crop failed: ${crop_res.error_reason}'
	assert crop_res.width == 32 && crop_res.height == 32, 'crop dims ${crop_res.width}x${crop_res.height}'
	for y := 0; y < 32; y++ {
		for x := 0; x < 32; x++ {
			co := (y * 32 + x) * 4
			so := ((y + 16) * x54_w + (x + 16)) * 4
			assert crop_res.rgba[co] == src[so] && crop_res.rgba[co + 1] == src[so + 1]
				&& crop_res.rgba[co + 2] == src[so + 2] && crop_res.rgba[co + 3] == src[so + 3], 'crop pixel mismatch at ${x},${y}'
		}
	}
	assert crop_res.selection.len == 32 * 32
	mut crop_sel_on := 0
	for v in crop_res.selection {
		if v > 0 {
			crop_sel_on++
		}
	}
	assert crop_sel_on == 32 * 32, 'crop selection should fully cover cropped region, got ${crop_sel_on}'
}

fn x54_sel_active_count(sel []u8) int {
	mut cnt := 0
	for v in sel {
		if v > 0 {
			cnt++
		}
	}
	return cnt
}

fn test_transform_ops_selection_mask_handling_extra() {
	src := x54_textured_rgba()
	empty_sel := x54_empty_sel()
	center_sel := x54_center_sel()
	xform_jsons := [
		'{"op":"xform.basic","params":{"mode":"flip_h"}}',
		'{"op":"xform.perspective","params":{"points":[0.1,0.05,0.9,0.08,0.95,0.92,0.05,0.95]}}',
		'{"op":"xform.liquify","params":{"mode":"swirl","cx":0.5,"cy":0.5,"radius":0.35,"strength":1.2}}',
	]
	for xj in xform_jsons {
		item := x54_parse_nested(xj) or { panic(err) }
		res_e := x54_run_single(src, empty_sel, item)
		assert res_e.ok, '${item.op} empty-sel failed: ${res_e.error_reason}'
		assert x54_sel_active_count(res_e.selection) == 0, '${item.op} must keep empty selection empty'
		assert x54_count_diff(res_e.rgba, src) > 0, '${item.op} must actually transform pixels'
		res_s := x54_run_single(src, center_sel, item)
		assert res_s.ok, '${item.op} active-sel failed: ${res_s.error_reason}'
		assert x54_sel_active_count(res_s.selection) > 0, '${item.op} must preserve active selection'
	}
}

fn test_fast_verify_wires_extra_ops_tests() {
	root := os.dir(os.dir(os.dir(@FILE)))
	fv := os.read_file(os.join_path(root, 'scripts/fast_verify.sh')) or { panic(err) }
	assert fv.contains('src/server/image_ops_all_54_test.v')
	assert fv.contains('src/server/image_ops_54_contract_extra_test.v')
}
