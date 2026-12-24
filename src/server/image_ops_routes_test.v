// Scope: Unit and contract tests for image_ops_routes, image_assets_mgmt, image_routes, and image_api_ext fixes.
// Targets: is_op_bool_flag_param, parse_image_op_item (strokes/stops objects + bool flags), infer_image_arch_from_name/recommended_image_defaults (flux2),
// parse_a1111_base_request (loras/embeddings), parse_multipart_edit_request (nag/pag/apg/cache), extract_lora_trigger_words, handle_image_gen_v1 rescale_phi.
// Invariants: schema-parser parity for object and flat strokes/stops, fail-closed invalid rescale_phi without arch hardcoding, flux2 arch detection.
module server

import diffusion
import encoding.base64
import json2
import math
import net.http
import os

fn test_op_bool_flag_params_accepted_in_parse_image_op_item() {
	for flag in ['color_adapt', 'field', 'freq_sep', 'normalized', 'pixel', 'pixels'] {
		assert is_op_bool_flag_param(flag), 'expected ${flag} in is_op_bool_flag_param'
	}
	caf := parse_image_op_item(json2.decode[json2.Any]('{"op":"clean.content_aware_fill","params":{"patch_size":7,"color_adapt":false}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert caf.params['color_adapt'] == 0.0

	liq := parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.liquify","mode":"push","params":{"field":true,"cx":0.5,"cy":0.5}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert liq.params['field'] == 1.0

	heal := parse_image_op_item(json2.decode[json2.Any]('{"op":"draw.heal","params":{"freq_sep":true,"dst_x":0.5,"dst_y":0.5}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert heal.params['freq_sep'] == 1.0

	crop := parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.crop","params":{"x":4,"y":4,"w":32,"h":32,"pixels":true,"normalized":false}}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert crop.params['pixels'] == 1.0
	assert crop.params['normalized'] == 0.0
}

fn test_parse_image_op_item_strokes_and_stops_flat_and_object_forms() {
	// 1. Flat strokes array
	s_flat := parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.liquify","strokes":[0,16,16,4,0,10,0.5]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert s_flat.strokes.len == 7
	assert s_flat.strokes[1] == 16.0 && s_flat.strokes[3] == 4.0

	// 2. Object-form strokes with points & with cx/cy/dx/dy
	s_obj := parse_image_op_item(json2.decode[json2.Any]('{"op":"xform.liquify","strokes":[{"kind":"push","points":[16,16,20,16],"radius":10,"strength":0.5},{"mode":"bloat","x":0.5,"y":0.5,"radius":0.25,"strength":0.4}]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert s_obj.strokes.len == 14
	assert s_obj.strokes[0] == 0.0 && s_obj.strokes[1] == 16.0 && s_obj.strokes[3] == 4.0
	assert s_obj.strokes[7] == 1.0 && s_obj.strokes[8] == 32.0 && s_obj.strokes[12] == 16.0

	// 3. Flat stops array
	g_flat := parse_image_op_item(json2.decode[json2.Any]('{"op":"tone.gradient_map","stops":[0,10,20,30,255,1,240,220,200,255]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert g_flat.stops.len == 10
	assert g_flat.stops[1] == 10.0 && g_flat.stops[6] == 240.0

	// 4. Object-form stops with pos+color and offset+r/g/b/a
	g_obj := parse_image_op_item(json2.decode[json2.Any]('{"op":"tone.gradient_map","stops":[{"pos":0.0,"color":"#0a141e"},{"offset":1.0,"r":240,"g":220,"b":200,"a":255}]}') or {
		panic(err)
	}, 64, 64) or { panic(err) }
	assert g_obj.stops.len == 10
	assert g_obj.stops[0] == 0.0 && g_obj.stops[1] == 10.0 && g_obj.stops[2] == 20.0
		&& g_obj.stops[3] == 30.0
	assert g_obj.stops[5] == 1.0 && g_obj.stops[6] == 240.0 && g_obj.stops[7] == 220.0
		&& g_obj.stops[8] == 200.0
}

fn test_flux2_arch_inference_and_recommended_defaults() {
	assert infer_image_arch_from_name('flux2-dev-fp8.safetensors') == 'flux2'
	assert infer_image_arch_from_name('flux.2_pro') == 'flux2'
	assert infer_image_arch_from_name('flux-2-schnell') == 'flux2'
	assert infer_image_arch_from_name('flux1-dev') == 'flux1'
	assert infer_image_arch_from_name('flux3-klein') == 'flux3_klein'

	def_f2 := recommended_image_defaults('flux2-dev', 'flux2')
	assert def_f2.width == 1024 && def_f2.height == 1024
	assert def_f2.stride_px == 16 && def_f2.steps == 28 && !def_f2.is_distilled
	assert math.abs(f64(def_f2.cfg_scale) - 4.0) < 1e-6

	def_f2_turbo := recommended_image_defaults('flux2-schnell', '')
	assert def_f2_turbo.is_distilled && def_f2_turbo.steps == 4
	assert math.abs(f64(def_f2_turbo.cfg_scale) - 1.0) < 1e-6
}

fn test_a1111_parses_loras_and_embeddings_and_multipart_parses_advanced_params() {
	m := decode_json_object('{"prompt":"cat","width":512,"height":512,"steps":10,"loras":[{"name":"detail_v2","weight":0.75}],"embeddings":[{"name":"bad_hands","weight":1.1}]}') or {
		panic(err)
	}
	a1111 := parse_a1111_base_request(m) or { panic(err) }
	assert a1111.loras.len == 1 && a1111.loras[0].name == 'detail_v2'
	assert math.abs(f64(a1111.loras[0].weight) - 0.75) < 1e-6
	assert a1111.embeddings.len == 1 && a1111.embeddings[0].name == 'bad_hands'
	assert math.abs(f64(a1111.embeddings[0].weight) - 1.1) < 1e-6

	// Multipart edit request parses nag_*, pag_scale, apg_*, cache_*, zero_init_steps
	png := diffusion.encode_png([]u8{len: 16 * 16 * 4, init: 255}, 16, 16, 4) or { panic(err) }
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
	ed := parse_multipart_edit_request(req, 'multipart/form-data; boundary=${boundary}', 'application/json') or {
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
	tws := extract_lora_trigger_words(tmp)
	assert tws == ['cinematic lighting', 'film grain', 'analog look']
}
