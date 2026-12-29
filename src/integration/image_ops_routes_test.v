// Scope: Unit and contract tests for image_ops_routes, image_assets_mgmt, image_routes, and image_api_ext fixes.
// Targets: is_op_bool_flag_param, parse_image_op_item (strokes/stops objects + bool flags), infer_image_arch_from_name/recommended_image_defaults (flux2),
// parse_a1111_base_request (loras/embeddings), parse_multipart_edit_request (nag/pag/apg/cache), extract_lora_trigger_words, /v1/image/ops, /v1/image/agent/commit, /v1/image/agent/skills, security.required_scope_for_route.
// Invariants: schema-parser parity for object and flat strokes/stops, flux2 arch detection, auth denies read/unauth requests with exact status/payloads.
module integration

import config
import diffusion.imaging
import encoding.base64
import json2
import math
import net.http
import os
import server.admin
import server.http as srv_http
import server.image_agent
import server.image_routes
import server.infra
import server.security
import kv.core

fn test_op_bool_flag_params_accepted_in_parse_image_op_item() {
	for flag in ['color_adapt', 'field', 'freq_sep', 'normalized', 'pixel', 'pixels'] {
		assert image_agent.is_op_bool_flag_param(flag), 'expected ${flag} in is_op_bool_flag_param'
	}
	caf := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"clean.content_aware_fill","params":{"patch_size":7,"color_adapt":false}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert caf.params['color_adapt'] == 0.0

	liq := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.liquify","mode":"push","params":{"field":true,"cx":0.5,"cy":0.5}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert liq.params['field'] == 1.0

	heal := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"draw.heal","params":{"freq_sep":true,"dst_x":0.5,"dst_y":0.5}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert heal.params['freq_sep'] == 1.0

	crop := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.crop","params":{"x":4,"y":4,"w":32,"h":32,"pixels":true,"normalized":false}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert crop.params['pixels'] == 1.0
	assert crop.params['normalized'] == 0.0
}

fn test_parse_image_op_item_strokes_and_stops_flat_and_object_forms() {
	// 1. Flat strokes array
	s_flat := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.liquify","strokes":[0,16,16,4,0,10,0.5]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert s_flat.strokes.len == 7
	assert s_flat.strokes[1] == 16.0 && s_flat.strokes[3] == 4.0

	// 2. Object-form strokes with points & with cx/cy/dx/dy
	s_obj := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.liquify","strokes":[{"kind":"push","points":[16,16,20,16],"radius":10,"strength":0.5},{"mode":"bloat","x":0.5,"y":0.5,"radius":0.25,"strength":0.4}]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert s_obj.strokes.len == 14
	assert s_obj.strokes[0] == 0.0 && s_obj.strokes[1] == 16.0 && s_obj.strokes[3] == 4.0
	assert s_obj.strokes[7] == 1.0 && s_obj.strokes[8] == 32.0 && s_obj.strokes[12] == 16.0

	// 3. Flat stops array
	g_flat := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"tone.gradient_map","stops":[0,10,20,30,255,1,240,220,200,255]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert g_flat.stops.len == 10
	assert g_flat.stops[1] == 10.0 && g_flat.stops[6] == 240.0

	// 4. Object-form stops with pos+color and offset+r/g/b/a
	g_obj := image_routes.parse_image_op_item(json2.decode[json2.Any]('{"op":"tone.gradient_map","stops":[{"pos":0.0,"color":"#0a141e"},{"offset":1.0,"r":240,"g":220,"b":200,"a":255}]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert g_obj.stops.len == 10
	assert g_obj.stops[0] == 0.0 && g_obj.stops[1] == 10.0 && g_obj.stops[2] == 20.0
		&& g_obj.stops[3] == 30.0
	assert g_obj.stops[5] == 1.0 && g_obj.stops[6] == 240.0 && g_obj.stops[7] == 220.0
		&& g_obj.stops[8] == 200.0
}

fn test_flux2_arch_inference_and_recommended_defaults() {
	assert image_routes.infer_image_arch_from_name('flux2-dev-fp8.safetensors') == 'flux2'
	assert image_routes.infer_image_arch_from_name('flux.2_pro') == 'flux2'
	assert image_routes.infer_image_arch_from_name('flux-2-schnell') == 'flux2'
	assert image_routes.infer_image_arch_from_name('flux1-dev') == 'flux1'
	assert image_routes.infer_image_arch_from_name('flux3-klein') == 'flux3_klein'

	def_f2 := image_routes.recommended_image_defaults('flux2-dev', 'flux2')
	assert def_f2.width == 1024 && def_f2.height == 1024
	assert def_f2.stride_px == 16 && def_f2.steps == 28 && !def_f2.is_distilled
	assert math.abs(f64(def_f2.cfg_scale) - 4.0) < 1e-6

	def_f2_turbo := image_routes.recommended_image_defaults('flux2-schnell', '')
	assert def_f2_turbo.is_distilled && def_f2_turbo.steps == 4
	assert math.abs(f64(def_f2_turbo.cfg_scale) - 1.0) < 1e-6
}

fn test_a1111_parses_loras_and_embeddings_and_multipart_parses_advanced_params() {
	m := infra.decode_json_object('{"prompt":"cat","width":512,"height":512,"steps":10,"loras":[{"name":"detail_v2","weight":0.75}],"embeddings":[{"name":"bad_hands","weight":1.1}]}') or {
		panic(err)
	}
	mut irh_a := image_routes.ImageRoutesHandler{}
	a1111 := image_routes.parse_a1111_base_request_with_state(mut irh_a, m) or { panic(err) }
	assert a1111.loras.len == 1 && a1111.loras[0].name == 'detail_v2'
	assert math.abs(f64(a1111.loras[0].weight) - 0.75) < 1e-6
	assert a1111.embeddings.len == 1 && a1111.embeddings[0].name == 'bad_hands'
	assert math.abs(f64(a1111.embeddings[0].weight) - 1.1) < 1e-6

	// Multipart edit request parses nag_*, pag_scale, apg_*, cache_*, zero_init_steps
	png := imaging.encode_png([]u8{len: 16 * 16 * 4, init: 255}, 16, 16, 4) or { panic(err) }
	b64 := base64.encode(png)
	boundary := 'esvTestBoundary123'
	mut body := ''
	fields := {
		'image':               b64
		'prompt':              'polish'
		'width':               '512'
		'height':              '512'
		'steps':               '10'
		'nag_scale':           '2.5'
		'nag_tau':             '1.2'
		'nag_alpha':           '0.5'
		'pag_scale':           '1.75'
		'apg_momentum':        '-0.5'
		'apg_norm_threshold':  '15.0'
		'apg_parallel_weight': '0.25'
		'cache_thresh':        '0.12'
		'cache_order':         '2'
		'cache_interval':      '3'
		'zero_init_steps':     '1'
		'rescale_phi':         '0.7'
	}
	for k, v in fields {
		body += '--${boundary}\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n'
	}
	body += '--${boundary}--\r\n'
	req := http.Request{
		method: .post
		data:   body
	}
	mut irh := &image_routes.ImageRoutesHandler{}
	ed := image_routes.parse_multipart_edit_request(mut irh, req, 'multipart/form-data; boundary=${boundary}', 'application/json') or {
		panic(err)
	}
	assert math.abs(f64(ed.base.nag_scale) - 2.5) < 1e-5
	assert math.abs(f64(ed.base.nag_tau) - 1.2) < 1e-5
	assert math.abs(f64(ed.base.nag_alpha) - 0.5) < 1e-5
	assert math.abs(f64(ed.base.pag_scale) - 1.75) < 1e-5
	assert math.abs(f64(ed.base.apg_momentum) + 0.5) < 1e-5
	assert math.abs(f64(ed.base.apg_norm_threshold) - 15.0) < 1e-5
	assert math.abs(f64(ed.base.apg_parallel_weight) - 0.25) < 1e-5
	assert math.abs(f64(ed.base.cache_thresh) - 0.12) < 1e-5
	assert ed.base.cache_order == 2 && ed.base.cache_interval == 3 && ed.base.zero_init_steps == 1
	assert math.abs(f64(ed.base.rescale_phi) - 0.7) < 1e-5
}

fn test_extract_lora_trigger_words_from_safetensors_metadata() {
	tmp := os.join_path(os.temp_dir(), 'esv_lora_tw_${os.getpid()}.safetensors')
	defer { os.rm(tmp) or {} }
	hdr := '{"__metadata__":{"trigger_words":"cinematic lighting, film grain","modelspec.trigger_words":"analog look"}}'
	mut bytes := []u8{cap: 8 + hdr.len}
	hlen := u64(hdr.len)
	for i := 0; i < 8; i++ {
		bytes << u8((hlen >> u64(i * 8)) & 0xff)
	}
	bytes << hdr.bytes()
	os.write_file_array(tmp, bytes) or { panic(err) }
	tws := image_routes.extract_lora_trigger_words(tmp)
	assert tws == ['cinematic lighting', 'film grain', 'analog look']
}

const ir54_w = 64
const ir54_h = 64

fn ir54_textured_rgba() []u8 {
	mut rgba := []u8{len: ir54_w * ir54_h * 4}
	for y := 0; y < ir54_h; y++ {
		for x := 0; x < ir54_w; x++ {
			off := (y * ir54_w + x) * 4
			if x < 6 || x >= ir54_w - 6 || y < 6 || y >= ir54_h - 6 {
				rgba[off] = 16
				rgba[off + 1] = 20
				rgba[off + 2] = 26
				rgba[off + 3] = 0
				continue
			}
			mut r := 35 + (x * 190) / ir54_w
			mut g := 30 + (y * 180) / ir54_h
			mut b := 210 - ((x + y) * 140) / (ir54_w + ir54_h)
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
				r = 225 - (dx * dx + dy * dy) / 4
				g = 120 + (dy + 14) * 3
				b = 45 + (dx + 14) * 2
			}
			mut a := 255
			if x >= 10 && x < 22 && y >= 10 && y < 22 {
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

fn ir54_encode_rgba_b64(rgba []u8) string {
	png := imaging.encode_png(rgba, ir54_w, ir54_h, 4) or { panic(err) }
	return base64.encode(png)
}

fn ir54_count_diff(a []u8, b []u8) int {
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

fn ir54_assert_route_err(mut h srv_http.Handler, method http.Method, url string, body string, key string,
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
	em := infra.decode_json_object(r.body) or { panic('route error invalid JSON: ${r.body}') }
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
	disk_dir := os.join_path(os.temp_dir(), 'esv_img_ops_routes_${os.getpid()}')
	os.rmdir_all(disk_dir) or {}
	mut store := security.new_scoped_api_key_store()
	store.register_key('img-read-key', [.read], 'reader')
	store.register_key('img-infer-key', [.inference], 'infer')
	store.register_key('img-admin-key', [.admin], 'admin')
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:    'test-model'
		disk_tier_path: disk_dir
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ scoped_auth: store })
	defer {
		h.close_resources()
		os.rmdir_all(disk_dir) or {}
	}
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
	src64 := ir54_textured_rgba()
	png_b64 := ir54_encode_rgba_b64(src64)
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
	m := infra.decode_json_object(r_ok.body) or { panic('invalid 200 payload: ${err.msg()}') }
	assert (m['ok'] or { json2.Any(false) }).bool() == true
	assert (m['width'] or { json2.Any(0) }).int() == ir54_w && (m['height'] or { json2.Any(0) }).int() == ir54_h
	assert (m['applied_count'] or { json2.Any(0) }).int() == 2
	assert (m['image_b64'] or { json2.Any('') }).str().len > 0
	assert (m['selection_active'] or { json2.Any(false) }).bool() == false
	assert (m['selection_coverage'] or { json2.Any(0.0) }).f64() == 0.0
	assert (m['selection_bbox'] or { json2.Any([]json2.Any{}) }).as_array().len == 4
	assert (m['latency_ms'] or { json2.Any(0.0) }).f64() >= 0.0
	out_px := image_routes.decode_bounded_image_b64((m['image_b64'] or { json2.Any('') }).str(), 'route_ok_payload') or { panic(err) }
	out_rgba := image_routes.to_rgba_u8(out_px) or { panic(err) }
	assert out_px.width == ir54_w && out_px.height == ir54_h
	assert ir54_count_diff(src64, out_rgba) > 0, 'route success did not apply pixel-changing ops'

	// Method guard: GET is 405 with error envelope code=method_not_allowed.
	r_get := h.handle(req(.get, '/v1/image/ops', '', 'img-admin-key'))
	assert r_get.status_code == 405
	gm := infra.decode_json_object(r_get.body) or { panic(err) }
	g_err := (gm['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (g_err['code'] or { json2.Any('') }).str() == 'method_not_allowed'
	assert (g_err['type'] or { json2.Any('') }).str() == 'invalid_request_error'
	assert (g_err['message'] or { json2.Any('') }).str().contains('POST required')

	// Route-level error payloads (flat ok=false shape from handle_image_ops).
	ir54_assert_route_err(mut h, .post, '/v1/image/ops', '{not-json', 'img-infer-key',
		400, 'Invalid JSON body', -1, '')
	ir54_assert_route_err(mut h, .post, '/v1/image/ops', '{"image_b64":"${png_b64}"}',
		'img-infer-key', 400, 'Missing "ops" array', -1, '')
	ir54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":"nope"}', 'img-infer-key', 400, 'must be a JSON array', -1, '')
	ir54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":[{"op":"bogus.unknown_op"}]}', 'img-infer-key',
		400, 'unknown', 0, 'bogus.unknown_op')
	ir54_assert_route_err(mut h, .post, '/v1/image/ops', body_ok, 'img-infer-key',
		400, 'unknown', 1, 'tone.black_white_check_absent_never')
	ir54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"not-a-png","ops":[]}', 'img-infer-key', 400,
		'invalid base64 image data', -1, '')
	ir54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","selection_b64":"not-a-mask","ops":[]}', 'img-infer-key',
		400, 'invalid base64', -1, '')

	// > image_ops_max_ops items must be rejected fail-closed with the documented cap.
	mut many := []string{}
	for i := 0; i < 65; i++ {
		many << '{"op":"tone.levels","params":{"gamma":1.1}}'
	}
	ir54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":[${many.join(',')}]}', 'img-infer-key',
		400, 'exceeds max 64', -1, '')

	// Exec-time failure (parse ok, exec rejects) maps to 400 with exact op fields.
	ir54_assert_route_err(mut h, .post, '/v1/image/ops',
		'{"image_b64":"${png_b64}","ops":[{"op":"tone.desaturate","params":{"mode":"bogus"}}]}',
		'img-infer-key', 400, 'unsupported', 0, 'tone.desaturate')

	// /v1/image/agent/commit scope + payload contract and method guard.
	c_unauth := h.handle(req(.post, '/v1/image/agent/commit', '{}', ''))
	assert c_unauth.status_code == 401, 'commit unauth expected 401, got ${c_unauth.status_code}'
	c_read := h.handle(req(.post, '/v1/image/agent/commit', '{}', 'img-read-key'))
	assert c_read.status_code == 403, 'commit read scope expected 403, got ${c_read.status_code}'
	c_infer_bad := h.handle(req(.post, '/v1/image/agent/commit', '{not-json', 'img-infer-key'))
	assert c_infer_bad.status_code == 400
	c_infer_bad_map := infra.decode_json_object(c_infer_bad.body) or { panic(err) }
	assert ((c_infer_bad_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_json'
	c_infer_unknown := h.handle(req(.post, '/v1/image/agent/commit',
		'{"action":"bogus_action"}', 'img-infer-key'))
	assert c_infer_unknown.status_code == 400
	c_infer_unknown_map := infra.decode_json_object(c_infer_unknown.body) or { panic(err) }
	assert ((c_infer_unknown_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_action'
	c_missing := h.handle(req(.post, '/v1/image/agent/commit', '{"action":"accept"}',
		'img-infer-key'))
	assert c_missing.status_code == 400
	c_missing_map := infra.decode_json_object(c_missing.body) or { panic(err) }
	assert ((c_missing_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'missing_layer_id'
	c_accept := h.handle(req(.post, '/v1/image/agent/commit',
		'{"action":"accept","layer_id":"S1","kind":"mask"}', 'img-infer-key'))
	assert c_accept.status_code == 200
	c_acc_map := infra.decode_json_object(c_accept.body) or { panic(err) }
	assert (c_acc_map['ok'] or { json2.Any(false) }).bool() == true && (c_acc_map['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (c_acc_map['kind'] or { json2.Any('') }).str() == 'mask' && (c_acc_map['stateless'] or { json2.Any(false) }).bool() == true
	c_reject := h.handle(req(.post, '/v1/image/agent/commit',
		'{"action":"reject","layer_id":"S2"}', 'img-infer-key'))
	assert c_reject.status_code == 200
	c_rej_map := infra.decode_json_object(c_reject.body) or { panic(err) }
	assert (c_rej_map['removed'] or { json2.Any(false) }).bool() == true && (c_rej_map['layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (c_rej_map['kind'] or { json2.Any('') }).str() == 'image' && (c_rej_map['stateless'] or { json2.Any(false) }).bool() == true
	c_revert := h.handle(req(.post, '/v1/image/agent/commit', '{"action":"revert"}',
		'img-infer-key'))
	assert c_revert.status_code == 200
	c_rev_map := infra.decode_json_object(c_revert.body) or { panic(err) }
	assert (c_rev_map['reverted'] or { json2.Any(false) }).bool() == true && (c_rev_map['stateless'] or { json2.Any(false) }).bool() == true
	c_get := h.handle(req(.get, '/v1/image/agent/commit', '', 'img-infer-key'))
	assert c_get.status_code == 405
	c_get_map := infra.decode_json_object(c_get.body) or { panic(err) }
	assert ((c_get_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'method_not_allowed'

	// /v1/image/agent/skills route negative payloads + traversal/id rejection.
	s_get_read := h.handle(req(.get, '/v1/image/agent/skills', '', 'img-read-key'))
	assert s_get_read.status_code == 200, 'skills GET with read key expected 200, got ${s_get_read.status_code}: ${s_get_read.body}'
	s_get_map := infra.decode_json_object(s_get_read.body) or { panic(err) }
	assert (s_get_map['ok'] or { json2.Any(false) }).bool() == true
	assert (s_get_map['skills'] or { json2.Any([]json2.Any{}) }).as_array().len >= 8
	s_post_unauth := h.handle(req(.post, '/v1/image/agent/skills', '{}', ''))
	assert s_post_unauth.status_code == 401
	s_post_read := h.handle(req(.post, '/v1/image/agent/skills', '{}', 'img-read-key'))
	assert s_post_read.status_code == 403
	s_post_badjson := h.handle(req(.post, '/v1/image/agent/skills', '{not-json', 'img-admin-key'))
	assert s_post_badjson.status_code == 400
	s_post_badjson_map := infra.decode_json_object(s_post_badjson.body) or { panic(err) }
	assert ((s_post_badjson_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_json'
	s_post_base := h.handle(req(.post, '/v1/image/agent/skills',
		'{"id":"localized_masked_inpaint","title":"T","summary":"S","body":"B"}', 'img-admin-key'))
	assert s_post_base.status_code == 400
	s_post_base_map := infra.decode_json_object(s_post_base.body) or { panic(err) }
	assert ((s_post_base_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'readonly_base_skill'
	s_delete_wrong_method := h.handle(req(.get, '/v1/image/agent/skills/localized_masked_inpaint',
		'', 'img-admin-key'))
	assert s_delete_wrong_method.status_code == 405
	s_delete_bad_id := h.handle(req(.delete, '/v1/image/agent/skills/BAD%20ID', '', 'img-admin-key'))
	assert s_delete_bad_id.status_code == 400
	s_delete_bad_map := infra.decode_json_object(s_delete_bad_id.body) or { panic(err) }
	assert ((s_delete_bad_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'invalid_skill_id'
	s_delete_base := h.handle(req(.delete, '/v1/image/agent/skills/background_swap', '',
		'img-admin-key'))
	assert s_delete_base.status_code == 400
	s_delete_base_map := infra.decode_json_object(s_delete_base.body) or { panic(err) }
	assert ((s_delete_base_map['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()['code'] or { json2.Any('') }).str() == 'readonly_base_skill'
	// Traversal-style path must not delete anything and must return an error.
	s_delete_trav := h.handle(req(.delete, '/v1/image/agent/skills/..%2F..%2Fetc', '',
		'img-admin-key'))
	assert s_delete_trav.status_code == 400 || s_delete_trav.status_code == 404
	assert !s_delete_trav.body.contains('"deleted":true')

	// Scope classification parity with the rest of the image edit surface.
	assert security.required_scope_for_route('POST', '/v1/image/ops') == .inference
	assert security.required_scope_for_route('POST', '/v1/image/agent/edit') == .inference
	assert security.required_scope_for_route('POST', '/v1/image/agent/commit') == .inference
	assert security.required_scope_for_route('POST', '/v1/image/agent/skills') == .admin
	assert security.required_scope_for_route('DELETE', '/v1/image/agent/skills/x') == .admin
}
