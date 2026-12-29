// Scope: Unit tests for multipart edit parity/bounds validation and sdapi img2img fail-closed checks.
// Targets: parse_multipart_edit_request, validate_image_gen_bounds, resolve_output_compression, handle_sdapi_img2img.
// Invariants: modern edit fields survive multipart parsing; invalid bounds return errors; extra img2img inputs return HTTP 400.
// Roofline: host-side HTTP request parsing and route validation.
module integration

import config
import diffusion.core
import diffusion.imaging
import encoding.base64
import json2
import math
import net.http
import kv.core as kv_core
import server.http as srv_http
import server.image_routes
import server.infra

fn val_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn build_multipart_body(boundary string, fields map[string]string) (http.Request, string) {
	mut body := ''
	for k, v in fields {
		body += '--${boundary}\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n'
	}
	body += '--${boundary}--\r\n'
	ct := 'multipart/form-data; boundary=${boundary}'
	return http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   body
	}, ct
}

fn make_tiny_png_b64_val() string {
	px := []u8{len: 16 * 16 * 3, init: 128}
	raw := imaging.encode_png(px, 16, 16, 3) or { panic(err) }
	return base64.encode(raw)
}

fn test_multipart_edit_modern_fields_and_bounds() {
	img_b64 := make_tiny_png_b64_val()
	boundary := '----esvTrackDBoundary'
	req, ct := build_multipart_body(boundary, {
		'image':                img_b64
		'prompt':               'edit scene'
		'width':                '64'
		'height':               '64'
		'steps':                '4'
		'cfg_scale':            '5.5'
		'n':                    '2'
		'quality':              'high'
		'color_match':          'histogram'
		'reference_images_b64': '["${img_b64}"]'
		'soft_blend':           'true'
		'tiled_upscale':        '{"scale":2.0,"tile_size":512,"overlap":64,"denoise":0.35,"seam_pass":true}'
		'regional_zones':       '[{"x1":0,"y1":0,"x2":0.5,"y2":1,"prompt":"sky","weight":1.0,"feather":0.05}]'
		'guidance_clamp':       '{"enabled":true,"mimic_scale":6.0,"percentile":0.98}'
		'blur_contrast':        '{"scale":0.5}'
		'spectral_balance':     '{"b1":1.1,"b2":1.3,"s1":0.9,"s2":0.4}'
	})
	mut irh := &image_routes.ImageRoutesHandler{}
	parsed := image_routes.parse_multipart_edit_request(mut irh, req, ct, '') or { panic(err) }
	assert parsed.base.n == 2
	assert parsed.base.width == 64 && parsed.base.height == 64
	assert parsed.base.steps == 4
	assert parsed.base.output_compression == 95
	assert parsed.base.color_match == 'histogram'
	assert parsed.reference_images_b64.len == 1
	assert parsed.base.reference_images_b64.len == 1
	assert parsed.base.reference_guide.weight > 0.0
	assert parsed.soft_blend.enabled
	assert parsed.tiled_upscale.enabled && parsed.tiled_upscale.seam_pass
	assert parsed.base.regional_zones.len == 1 && parsed.base.regional_zones[0].prompt == 'sky'
	assert parsed.base.guidance_clamp.enabled && parsed.base.guidance_clamp.mimic_scale == 6.0
	assert parsed.base.blur_contrast.scale == 0.5
	assert parsed.base.spectral_balance.b1 > 1.09 && parsed.base.spectral_balance.s2 > 0.39

	// Explicit output_compression takes precedence over quality.
	req_comp, ct_comp := build_multipart_body(boundary, {
		'image':              img_b64
		'quality':            'low'
		'output_compression': '88'
	})
	parsed_comp := image_routes.parse_multipart_edit_request(mut irh, req_comp, ct_comp, '') or { panic(err) }
	assert parsed_comp.base.output_compression == 88

	// Out-of-bounds steps, width, cfg_scale, and n must be rejected.
	for bad in [
		map[string]string{
			'image': img_b64
			'steps': '201'
		},
		map[string]string{
			'image': img_b64
			'steps': '0'
		},
		map[string]string{
			'image': img_b64
			'width': '8'
		},
		map[string]string{
			'image':     img_b64
			'cfg_scale': '51.0'
		},
		map[string]string{
			'image': img_b64
			'n':     '17'
		},
		map[string]string{
			'image': img_b64
			'n':     '0'
		},
	] {
		bad_req, bad_ct := build_multipart_body(boundary, bad)
		mut failed := false
		_ = image_routes.parse_multipart_edit_request(mut irh, bad_req, bad_ct, '') or {
			failed = true
			core.ImageEditRequest{}
		}
		assert failed, 'expected multipart bounds rejection for ${bad}'
	}
}

fn test_sdapi_img2img_rejects_extra_inputs_and_n_iter() {
	_, mut h := val_new_handler()
	defer { h.close_resources() }
	img_b64 := make_tiny_png_b64_val()

	// Multiple init_images must fail closed with HTTP 400.
	r_multi := h.handle(http.Request{
		method: .post
		url:    '/sdapi/v1/img2img'
		data:   '{"init_images":["${img_b64}","${img_b64}"],"prompt":"test","width":64,"height":64,"steps":2}'
	})
	assert r_multi.status_code == 400
	em := (json2.decode[json2.Any](r_multi.body) or { panic(err) }).as_map()
	assert (em['error'] or { panic('missing error') }).as_map()['message'] or { panic('missing message') }.str().contains('at most 1')

	// n_iter > 1 must fail closed with HTTP 400.
	r_iter := h.handle(http.Request{
		method: .post
		url:    '/sdapi/v1/img2img'
		data:   '{"init_images":["${img_b64}"],"n_iter":2,"prompt":"test","width":64,"height":64,"steps":2}'
	})
	assert r_iter.status_code == 400
	ei := (json2.decode[json2.Any](r_iter.body) or { panic(err) }).as_map()
	assert (ei['error'] or { panic('missing error') }).as_map()['message'] or { panic('missing message') }.str().contains('n_iter')

	// n_iter == 0 must also fail closed with HTTP 400.
	r_iter0 := h.handle(http.Request{
		method: .post
		url:    '/sdapi/v1/img2img'
		data:   '{"init_images":["${img_b64}"],"n_iter":0,"prompt":"test","width":64,"height":64,"steps":2}'
	})
	assert r_iter0.status_code == 400
}

fn test_a1111_controlnet_union_mode_and_control_type_parsing() {
	raw_um := '{"alwayson_scripts":{"controlnet":{"args":[{"enabled":true,"model":"union_cn","input_image":"abc","union_mode":"Canny"},{"enabled":true,"model":"union_cn2","input_image":"def","control_type":"Depth"}]}}}'
	m := infra.decode_json_object(raw_um) or { panic(err) }
	cns := image_routes.parse_a1111_controlnets(m) or { panic(err) }
	assert cns.len == 2
	assert cns[0].union_mode == 'canny'
	assert cns[1].union_mode == 'depth'

	// Invalid control_mode, non-bool enabled, and out-of-bounds weight/guidance must fail closed.
	for bad in [
		'{"alwayson_scripts":{"controlnet":{"args":[{"enabled":true,"model":"cn","input_image":"abc","control_mode":"invalid_mode"}]}}}',
		'{"alwayson_scripts":{"controlnet":{"args":[{"enabled":"yes","model":"cn","input_image":"abc"}]}}}',
		'{"alwayson_scripts":{"controlnet":{"args":[{"enabled":true,"model":"cn","input_image":"abc","weight":5.0}]}}}',
		'{"alwayson_scripts":{"controlnet":{"args":[{"enabled":true,"model":"cn","input_image":"abc","guidance_start":0.8,"guidance_end":0.2}]}}}',
	] {
		bm := infra.decode_json_object(bad) or { panic(err) }
		if _ := image_routes.parse_a1111_controlnets(bm) {
			assert false, 'parse_a1111_controlnets must reject: ${bad}'
		}
	}
}

fn test_json_controlnet_units_union_mode_preset() {
	raw := '[{"enabled":true,"model":"union_cn","image_b64":"abc","union_mode":"Lineart"},{"enabled":true,"model":"union_cn2","image_b64":"def","control_type":"Depth","weight":0.42}]'
	arr := json2.decode[json2.Any](raw) or { panic(err) }
	cns := image_routes.parse_json_controlnet_units(arr) or { panic(err) }
	assert cns.len == 2
	assert cns[0].union_mode == 'lineart'
	exp_w, exp_gs, exp_ge := core.default_union_cn_preset('lineart')
	assert cns[0].weight == exp_w
	assert cns[0].guidance_start == exp_gs
	assert cns[0].guidance_end == exp_ge
	assert cns[1].union_mode == 'depth'
	assert math.abs(f64(cns[1].weight - f32(0.42))) < 1e-5
}

fn test_image_preview_and_wave_params_roundtrip() {
	mut irh_r := image_routes.ImageRoutesHandler{}
	image_routes.set_image_preview_b64(mut irh_r, 'aGVsbG8=')
	assert image_routes.get_image_preview_b64(mut irh_r) == 'aGVsbG8='
	image_routes.set_image_preview_b64(mut irh_r, '')
	assert image_routes.get_image_preview_b64(mut irh_r) == ''

	body := '{"model":"m","prompt":"hero","variation_seed":42,"variation_strength":0.25,"mimic_scale":6.0,"percentile":0.98,"spectral_balance":{"b1":1.1,"b2":1.3,"s1":0.9,"s2":0.4},"soft_blend":true,"blur_contrast_scale":0.5,"token_merge_ratio":0.2,"color_match":"histogram","regional_zones":[{"x1":0,"y1":0,"x2":0.5,"y2":1,"prompt":"sky","weight":1.0,"feather":0.05}],"tiled_upscale":{"scale":2.0,"tile_size":512,"overlap":64,"denoise":0.35,"seam_pass":true}}'
	m := infra.decode_json_object(body) or { panic(err) }
	req := image_routes.parse_openai_image_gen_request_with_state(mut irh_r, m, '') or { panic(err) }
	assert req.variation_seed == 42
	assert req.variation_strength > 0.24 && req.variation_strength < 0.26
	assert req.guidance_clamp.enabled && req.guidance_clamp.mimic_scale == 6.0
	assert req.blur_contrast.scale == 0.5
	assert req.spectral_balance.b1 > 1.09 && req.spectral_balance.s2 > 0.39
	assert req.token_merge_ratio > 0.19 && req.token_merge_ratio < 0.21
	assert req.color_match == 'histogram'
	assert req.regional_zones.len == 1 && req.regional_zones[0].prompt == 'sky'

	edit := image_routes.apply_wave_opts_to_edit_req(&core.ImageEditRequest{
		base:      req
		image_b64: 'x'
	}, m) or { panic(err) }
	assert edit.soft_blend.enabled
	assert edit.tiled_upscale.enabled && edit.tiled_upscale.seam_pass
	assert edit.tiled_upscale.tile_size == 512 && edit.tiled_upscale.overlap == 64
}
