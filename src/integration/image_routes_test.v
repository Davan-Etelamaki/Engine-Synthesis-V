// Unit tests for stateless HTTP image routes: OpenAI generations/edits (JSON and
// multipart/form-data), Accept: image/* binary responses, A1111 txt2img/img2img
// translation, catalog/control/preprocess endpoints, /health & /metrics fields,
// default-DENY 400 validation, and zero disk image writes.
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import math
import net.http
import os
import server.admin
import server.http as srv_http
import server.image_routes
import server.infra
import server.security
import time
import kv.core as kv_core

struct RouteTestTE {
	hidden int = 4
}

fn (t RouteTestTE) encode_prompt(prompt string, negative_prompt string, embeddings []core.EmbeddingUnit) !([]f32, []f32, int) {
	_ = embeddings
	cond := []f32{len: t.hidden, init: f32(prompt.len % 13) / f32(13.0)}
	uncond := []f32{len: t.hidden, init: f32(negative_prompt.len % 7) / f32(7.0)}
	return cond, uncond, 1
}

fn (t RouteTestTE) hidden_size() int {
	return t.hidden
}

struct RouteTestBackbone {
	kind core.DiffusionArch
}

fn (b RouteTestBackbone) predict(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int, controls [][]f32) ![]f32 {
	_ = cond_len
	_ = width
	_ = height
	_ = controls
	bias := if cond.len > 0 { cond[0] } else { f32(0.0) }
	mut out := []f32{len: latent.len}
	for i, v in latent {
		out[i] = v * f32(0.2) + bias * sigma
	}
	return out
}

fn (b RouteTestBackbone) arch() core.DiffusionArch {
	return b.kind
}

struct RouteTestVae {
	factor int = 16
}

fn (v RouteTestVae) encode(pixels []u8, width int, height int, channels int) !([]f32, int, int) {
	lw := width / v.factor
	lh := height / v.factor
	mut lat := []f32{len: lw * lh * 4}
	for i := 0; i < lat.len; i++ {
		lat[i] = f32(pixels[(i * channels) % pixels.len]) / f32(255.0)
	}
	return lat, lw, lh
}

fn (v RouteTestVae) decode(latent []f32, latent_w int, latent_h int, output_channels int) ![]u8 {
	w := latent_w * v.factor
	h := latent_h * v.factor
	mut out := []u8{len: w * h * output_channels}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			li := ((y / v.factor) * latent_w + (x / v.factor)) % latent.len
			mut b := int(latent[li] * 60.0 + 128.0)
			if b < 0 {
				b = 0
			}
			if b > 255 {
				b = 255
			}
			base := (y * w + x) * output_channels
			out[base] = u8(b)
			out[base + 1] = u8((b + x) & 0xff)
			out[base + 2] = u8((b + y) & 0xff)
			if output_channels == 4 {
				out[base + 3] = 180
			}
		}
	}
	return out
}

fn (v RouteTestVae) spatial_factor() int {
	return v.factor
}

fn img_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}
fn img_get(url string) http.Request {
	return http.Request{
		method: .get
		url:    url
	}
}
fn img_post(url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}
fn img_post_accept(url string, body string, accept string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	hdr.set(.accept, accept)
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

fn img_make_fixture_png_b64() ([]u8, string) {
	mut rgba := []u8{len: 64 * 64 * 4}
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			i := (y * 64 + x) * 4
			v := if x > 16 && x < 48 && y > 16 && y < 48 { u8(255) } else { u8(20) }
			rgba[i] = v
			rgba[i + 1] = v
			rgba[i + 2] = v
			rgba[i + 3] = 255
		}
	}
	png := imaging.encode_png(rgba, 64, 64, 4) or { panic(err) }
	return png, base64.encode(png)
}

fn test_image_routes_full_stateless_matrix() {
	root := os.join_path(os.temp_dir(), 'esv_img_routes_${os.getpid()}')
	os.rmdir_all(root) or {}
	models_dir := os.join_path(root, 'models')
	lora_dir := os.join_path(root, 'loras')
	cn_dir := os.join_path(root, 'controlnets')
	m1 := os.join_path(models_dir, 'qwen_21_base')
	m2 := os.join_path(models_dir, 'qwen_21_turbo')
	os.mkdir_all(m1) or { panic(err) }
	os.mkdir_all(m2) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer { os.rmdir_all(root) or {} }

	os.write_file(os.join_path(m1, 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}') or {
		panic(err)
	}
	os.write_file(os.join_path(m2, 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}') or {
		panic(err)
	}
	lora_hdr := '{"transformer.blocks.0.attn.to_q.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},"transformer.blocks.0.attn.to_q.lora_B.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[4,8]}}'
	os.write_file_array(os.join_path(lora_dir, 'ink_style.safetensors'), build_valid_safetensors_bytes(lora_hdr,
		8)) or { panic(err) }
	os.write_file_array(os.join_path(cn_dir, 'canny.safetensors'), []u8{len: 64, init: u8(2)}) or {
		panic(err)
	}

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      1024 * 1024
		lora_cache_bytes:       64 * 1024
		controlnet_cache_bytes: 64 * 1024
	})
	te := RouteTestTE{}
	vae := RouteTestVae{}
	eng.register_pipeline_components('qwen_21_base', .qwen_image_21, te, RouteTestBackbone{
		kind: .qwen_image_21
	}, vae) or { panic(err) }
	eng.register_pipeline_components('qwen_21_turbo', .qwen_image_21, te, RouteTestBackbone{
		kind: .qwen_image_21
	}, vae) or { panic(err) }
	eng.register_pipeline_components('sdxl_mem', .sdxl, te, RouteTestBackbone{
		kind: .sdxl
	}, vae) or { panic(err) }
	_, mut h := img_new_handler()
	eng.refresh_assets() or { panic(err) }
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer { image_routes.clear_image_engine(mut h.image_st) }
	raw_png, png_b64 := img_make_fixture_png_b64()

	// 1. /health and /metrics expose multimodal/image status and gauges.
	assert image_routes.image_engine_is_active(mut h.image_st)
	assert image_routes.image_engine_health_json(mut h.image_st).contains('"enabled":true')
	r_health := h.handle(img_get('/health'))
	assert r_health.status_code == 200
	assert r_health.body.contains('"image_gen"')
	assert r_health.body.contains('"image_engine":{"enabled":true')

	r_metrics := h.handle_metrics_with_image(img_get('/metrics'), map[string]string{})
	assert r_metrics.status_code == 200
	assert r_metrics.body.contains('es_image_models_total 3')
	assert r_metrics.body.contains('es_image_loras_total 1')

	// Direct route dispatch helper check.
	if resp_direct := h.try_handle_image_route(img_get('/v1/image/models'), '/v1/image/models', map[string]string{}) {
		assert resp_direct.status_code == 200 && resp_direct.body.contains('qwen_21_base')
	} else {
		assert false, 'try_handle_image_route must handle /v1/image/models'
	}

	// 2. Catalog endpoints + refresh.
	assert h.handle(img_get('/v1/image/models')).body.contains('qwen_21_base')
	assert h.handle(img_get('/v1/image/loras')).body.contains('ink_style')
	assert h.handle(img_get('/v1/image/embeddings')).status_code == 200
	assert h.handle(img_get('/v1/image/controlnets')).body.contains('canny')
	pre_body := h.handle(img_get('/v1/image/preprocessors')).body
	assert pre_body.contains('scribble')
	assert pre_body.contains('"ready":true')
	assert pre_body.contains('"ready":false')
	pre_arr := ((json2.decode[json2.Any](pre_body) or { panic(err) }).as_map()['preprocessors'] or {
		panic('missing preprocessors')
	}).as_array()
	mut checked_non_neural := false
	mut checked_openpose := false
	for p_any in pre_arr {
		pm := p_any.as_map()
		pname := (pm['name'] or { panic('missing name') }).str()
		needs := (pm['needs_neural_weights'] or { panic('missing needs_neural_weights') }).bool()
		is_ready := (pm['ready'] or { panic('missing ready') }).bool()
		if !needs {
			assert is_ready == true
			checked_non_neural = true
		}
		if pname == 'openpose' || pname == 'seg' {
			assert is_ready == false
			checked_openpose = true
		}
	}
	assert checked_non_neural && checked_openpose
	assert h.handle(img_get('/v1/image/samplers')).body.contains('dpmpp_2m')
	assert h.handle(img_get('/v1/image/presets')).body.contains('sketch_to_render')
	assert h.handle(img_post('/v1/image/refresh', '{}')).status_code == 200

	// 3. Hot-swap load with shared-component reuse.
	r_load1 := h.handle(img_post('/v1/image/models/load', '{"model":"qwen_21_base"}'))
	assert r_load1.status_code == 200 && r_load1.body.contains('"loaded":true')
	r_load2 := h.handle(img_post('/v1/image/models/load', '{"model":"qwen_21_turbo"}'))
	assert r_load2.status_code == 200 && r_load2.body.contains('"reused_components":2')

	// 4. Stateless preprocess endpoint.
	r_pre := h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_b64}","preprocessor":"canny"}'))
	assert r_pre.status_code == 200 && r_pre.body.contains('"mime_type":"image/png"')
	assert r_pre.body.contains('"stateless":true')

	// 5. OpenAI POST /v1/images/generations (JSON + Accept: image/png binary + transparent RGBA).
	r_gen := h.handle(img_post('/v1/images/generations', '{"model":"qwen_21_turbo","prompt":"minimal emblem","size":"64x64","steps":2,"seed":11,"background":"transparent","response_format":"data_uri"}'))
	assert r_gen.status_code == 200 && r_gen.body.contains('"b64_json":"')
	assert r_gen.body.contains('"channels":4') && r_gen.body.contains('data:image/png;base64,')

	r_bin := h.handle(img_post_accept('/v1/images/generations', '{"model":"qwen_21_turbo","prompt":"binary png","width":64,"height":64,"steps":2,"seed":12}',
		'image/png'))
	assert r_bin.status_code == 200
	assert r_bin.body.len > 8 && u8(r_bin.body[0]) == 0x89 && r_bin.body[1..4] == 'PNG'

	// 6. OpenAI POST /v1/images/edits (JSON base64 + multipart/form-data).
	r_edit_j := h.handle(img_post('/v1/images/edits', '{"model":"qwen_21_turbo","prompt":"brighten center","image_b64":"${png_b64}","mask_b64":"${png_b64}","width":64,"height":64,"steps":2,"strength":0.6,"mask_feather":2}'))
	assert r_edit_j.status_code == 200 && r_edit_j.body.contains('"stateless":true')

	boundary := '----esvTestBoundary'
	mp_body := '--${boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nqwen_21_turbo\r\n--${boundary}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nmultipart edit\r\n--${boundary}\r\nContent-Disposition: form-data; name="size"\r\n\r\n64x64\r\n--${boundary}\r\nContent-Disposition: form-data; name="steps"\r\n\r\n2\r\n--${boundary}\r\nContent-Disposition: form-data; name="strength"\r\n\r\n0.5\r\n--${boundary}\r\nContent-Disposition: form-data; name="image"; filename="in.png"\r\nContent-Type: image/png\r\n\r\n${raw_png.bytestr()}\r\n--${boundary}\r\nContent-Disposition: form-data; name="mask"; filename="m.png"\r\nContent-Type: image/png\r\n\r\n${raw_png.bytestr()}\r\n--${boundary}--\r\n'
	mut mp_hdr := http.new_header(
		key:   .content_type
		value: 'multipart/form-data; boundary=${boundary}'
	)
	r_edit_mp := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		header: mp_hdr
		data:   mp_body
	})
	assert r_edit_mp.status_code == 200 && r_edit_mp.body.contains('"b64_json":"')

	// 7. A1111 /sdapi/v1/txt2img (with <lora:...> and ControlNet args) and /sdapi/v1/img2img.
	r_sd_t2i := h.handle(img_post('/sdapi/v1/txt2img', '{"prompt":"crisp lineart <lora:ink_style:0.8>","width":64,"height":64,"steps":2,"sampler_name":"DPM++ 2M","override_settings":{"sd_model_checkpoint":"qwen_21_turbo"},"alwayson_scripts":{"controlnet":{"args":[{"enabled":true,"model":"canny","module":"scribble","weight":0.7,"input_image":"${png_b64}"}]}}}'))
	assert r_sd_t2i.status_code == 200 && r_sd_t2i.body.contains('"images":["')
	assert !r_sd_t2i.body.contains('crisp lineart')
	assert !r_sd_t2i.body.contains('alwayson_scripts')

	r_sd_i2i := h.handle(img_post('/sdapi/v1/img2img', '{"prompt":"secret restyle","init_images":["${png_b64}"],"mask":"${png_b64}","width":64,"height":64,"steps":2,"denoising_strength":0.6,"mask_blur":2,"override_settings":{"sd_model_checkpoint":"qwen_21_turbo"}}'))
	assert r_sd_i2i.status_code == 200 && r_sd_i2i.body.contains('"images":["')
	assert !r_sd_i2i.body.contains('secret restyle')
	assert !r_sd_i2i.body.contains('init_images')
	assert r_sd_i2i.body.contains('"has_mask":true')

	// 8. Default-DENY 400 checks.
	assert h.handle(img_post('/v1/images/generations', '{bad json')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"sdxl_mem","prompt":"x","width":64,"height":64,"steps":2,"background":"transparent"}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_21_turbo","prompt":"x","width":15,"height":15,"steps":2}')).status_code == 400
	assert h.handle(img_post('/sdapi/v1/img2img', '{"prompt":"missing image"}')).status_code == 400
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"!!!bad!!!","preprocessor":"canny"}')).status_code == 400
	mut bad_mp_hdr := http.new_header(key: .content_type, value: 'multipart/form-data')
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		header: bad_mp_hdr
		data:   'broken'
	}).status_code == 400

	// 9. Unload rejects inactive model and unloads active model cleanly.
	assert h.handle(img_post('/v1/image/models/unload', '{"model":"sdxl_mem"}')).status_code == 400
	assert h.handle(img_post('/v1/image/models/unload', '{"model":"qwen_21_turbo"}')).status_code == 200

	// 10. Zero generated/edited/control image files written to disk.
	assert (os.ls(m1) or { []string{} }).len == 1
	assert (os.ls(m2) or { []string{} }).len == 1
	assert (os.ls(lora_dir) or { []string{} }).len == 1
	assert (os.ls(cn_dir) or { []string{} }).len == 1

	// 11. Stateless Cache-Control: no-store & X-Image-Stateless: true headers on all image responses (incl. catalog/errors).
	for resp in [r_gen, r_bin, r_edit_j, r_edit_mp, r_pre, r_sd_t2i, r_sd_i2i] {
		assert (resp.header.get(.cache_control) or { '' }) == 'no-store'
		assert (resp.header.get_custom('X-Image-Stateless') or { '' }) == 'true'
	}
	r_cat_hdr := h.handle(img_get('/v1/image/models'))
	assert (r_cat_hdr.header.get(.cache_control) or { '' }) == 'no-store'
	assert (r_cat_hdr.header.get_custom('X-Image-Stateless') or { '' }) == 'true'
	r_err_hdr := h.handle(img_post('/v1/images/generations', '{bad json'))
	assert r_err_hdr.status_code == 400
	assert (r_err_hdr.header.get(.cache_control) or { '' }) == 'no-store'
	assert (r_err_hdr.header.get_custom('X-Image-Stateless') or { '' }) == 'true'

	// 12. JSON null/zero contract & case-insensitive multipart Content-Disposition.
	r_null_gen := h.handle(img_post('/v1/images/generations', '{"model":"qwen_21_turbo","prompt":"zero cfg","width":64,"height":64,"steps":null,"cfg_scale":0.0,"n":null,"seed":null}'))
	assert r_null_gen.status_code == 200
	assert !r_null_gen.body.contains('"seed":0,')
	r_zero_lora := h.handle(img_post('/v1/images/generations', '{"model":"qwen_21_turbo","prompt":"muted lora","width":64,"height":64,"steps":2,"cfg_scale":0,"loras":[{"name":"ink_style","weight":0,"start_step":0,"end_step":1}]}'))
	assert r_zero_lora.status_code == 200

	mp_upper_body := '--${boundary}\r\nContent-Disposition: form-data; NAME="model"\r\n\r\nqwen_21_turbo\r\n--${boundary}\r\nContent-Disposition: form-data; NAME="prompt"\r\n\r\nupper edit\r\n--${boundary}\r\nContent-Disposition: form-data; NAME="size"\r\n\r\n64x64\r\n--${boundary}\r\nContent-Disposition: form-data; NAME="steps"\r\n\r\n2\r\n--${boundary}\r\nContent-Disposition: form-data; NAME="image"; FILENAME="in.png"\r\nContent-Type: image/png\r\n\r\n${raw_png.bytestr()}\r\n--${boundary}--\r\n'
	r_edit_mp_ci := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		header: mp_hdr
		data:   mp_upper_body
	})
	assert r_edit_mp_ci.status_code == 200 && r_edit_mp_ci.body.contains('"stateless":true')

	// 13. Dynamic refresh detects newly staged .safetensors and surfaces validation errors.
	bad_sf := os.join_path(models_dir, 'corrupt_new.safetensors')
	os.write_file_array(bad_sf, []u8{len: 32, init: u8(0xff)}) or { panic(err) }
	r_ref_bad := h.handle(img_post('/v1/image/refresh', '{}'))
	assert r_ref_bad.status_code == 200
	assert r_ref_bad.body.contains('single-file validation failed for corrupt_new.safetensors')
	assert h.handle(img_get('/v1/image/models')).body.contains('"name":"corrupt_new.safetensors","arch":"unknown"')
	r_load_bad := h.handle(img_post('/v1/image/models/load', '{"model":"corrupt_new.safetensors"}'))
	assert r_load_bad.status_code == 400 && r_load_bad.body.contains('model_load_failed')

	// 14. Embedded admin UI parity & Image Studio zero-storage / zero-log regression guards.
	html := admin.admin_html()
	js := img_test_studio_js()
	assert html.contains('value="flow_map_klein"')
	assert html.contains('id="img_cfg" type="number" min="0" max="30"')
	assert html.contains('id="img_steps" type="number" min="1" max="200"')
	assert js.contains('imgStudioNumOr')
	assert js.contains('imgStudioShowMeta')
	assert js.contains('rep.errors')
	assert js.contains('// ---------- stateless Image Studio ----------')
	assert js.len > 100
	assert !js.contains('localStorage')
	assert js.contains("export const IMG_STUDIO_AGENT_CTX_KEY = 'esv_img_agent_ctx_v1';")
	assert js.contains("export const IMG_STUDIO_AGENT_SKILLS_KEY = 'esv_img_agent_skills_v1';")
	assert !js.contains('sessionStorage.getItem(IMG_STUDIO_AGENT_CTX_KEY)')
	assert !js.contains('sessionStorage.setItem(IMG_STUDIO_AGENT_CTX_KEY')
	assert !js.contains("sessionStorage.getItem('esv_img_agent_ctx_v1')")
	assert !js.contains("sessionStorage.setItem('esv_img_agent_ctx_v1'")
	assert js.count('sessionStorage.getItem(') == js.count('sessionStorage.getItem(IMG_STUDIO_AGENT_SKILLS_KEY)')
	assert js.count('sessionStorage.setItem(') == js.count('sessionStorage.setItem(IMG_STUDIO_AGENT_SKILLS_KEY,')
	assert js.count('sessionStorage.') == js.count('sessionStorage.removeItem(IMG_STUDIO_AGENT_CTX_KEY)') + js.count("sessionStorage.removeItem('esv_img_agent_ctx_v1')") + js.count('sessionStorage.getItem(IMG_STUDIO_AGENT_SKILLS_KEY)') + js.count('sessionStorage.setItem(IMG_STUDIO_AGENT_SKILLS_KEY,') + js.count('sessionStorage.removeItem(IMG_STUDIO_AGENT_SKILLS_KEY)')
	assert !js.contains('indexedDB')
	assert !js.contains('document.cookie')
	assert !js.contains('console.log')
	assert !js.contains('logLine(')
	assert html.contains('id="img_upload_zone"')
	assert html.contains('data-asset-tab="controlnet"')
	assert html.contains('id="img_mgmt_disk"')
	assert js.contains('imgStudioUploadChunked')
	assert js.contains('/v1/image/assets/upload')
	assert js.contains('/v1/image/assets?kind=')
}

fn img_test_studio_js() string {
	mut out := []string{}
	for p in admin.admin_asset_paths().filter(it.starts_with('js/studio/') && it.ends_with('.js')) {
		out << (admin.admin_asset(p) or { continue }).body
	}
	return out.join('\n')
}
fn img_delete(url string) http.Request {
	return http.Request{
		method: .delete
		url:    url
	}
}

fn img_post_bytes(url string, data []u8) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/octet-stream')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   data.bytestr()
	}
}

fn build_valid_safetensors_bytes(header_json string, payload_bytes int) []u8 {
	hdr := header_json.bytes()
	hlen := u64(hdr.len)
	mut out := []u8{cap: 8 + hdr.len + payload_bytes}
	for i := 0; i < 8; i++ {
		out << u8((hlen >> (i * 8)) & 0xff)
	}
	out << hdr
	for i := 0; i < payload_bytes; i++ {
		out << u8(i & 0xff)
	}
	return out
}

fn test_image_assets_mgmt_full_lifecycle() {
	root := os.join_path(os.temp_dir(), 'esv_img_mgmt_${os.getpid()}')
	os.rmdir_all(root) or {}
	models_dir := os.join_path(root, 'models')
	lora_dir := os.join_path(root, 'loras')
	emb_dir := os.join_path(root, 'embeddings')
	cn_dir := os.join_path(root, 'controlnets')
	m1 := os.join_path(models_dir, 'qwen_mgmt_a')
	os.mkdir_all(m1) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(emb_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer { os.rmdir_all(root) or {} }

	os.write_file(os.join_path(m1, 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}') or {
		panic(err)
	}

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		embeddings_dir:         emb_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      1024 * 1024
		lora_cache_bytes:       64 * 1024
		controlnet_cache_bytes: 64 * 1024
	})
	_, mut h := img_new_handler()
	eng.refresh_assets() or { panic(err) }
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer { image_routes.clear_image_engine(mut h.image_st) }
	admin.configure_image_asset_dirs_on(mut h.image_st.image_state, models_dir, lora_dir, emb_dir, cn_dir)

	// 1. Unified GET /v1/image/assets inventory + Cache-Control: no-store.
	r_inv0 := h.handle(img_get('/v1/image/assets'))
	assert r_inv0.status_code == 200
	assert (r_inv0.header.get(.cache_control) or { '' }) == 'no-store'
	assert r_inv0.body.contains('"models":[')
	assert r_inv0.body.contains('"loras":[')
	assert r_inv0.body.contains('"embeddings":[')
	assert r_inv0.body.contains('"controlnets":[')
	assert r_inv0.body.contains('"active_model":""')
	assert r_inv0.body.contains('"resident_bytes":0')
	assert r_inv0.body.contains('"budget_bytes":1048576')
	assert r_inv0.body.contains('"free_disk_bytes":')
	assert !r_inv0.body.contains('"free_disk_bytes":0')
	assert r_inv0.body.contains('qwen_mgmt_a')

	// 2. POST /v1/image/models/load returns "active_model" alongside "name" and "loaded":true.
	r_load := h.handle(img_post('/v1/image/models/load', '{"model":"qwen_mgmt_a"}'))
	assert r_load.status_code == 200
	assert (r_load.header.get(.cache_control) or { '' }) == 'no-store'
	assert r_load.body.contains('"name":"qwen_mgmt_a"')
	assert r_load.body.contains('"active_model":"qwen_mgmt_a"')
	assert r_load.body.contains('"loaded":true')

	// 3. Chunked 2-part upload -> valid .safetensors -> atomic rename -> discovered by GET /v1/image/assets.
	lora_bytes := build_valid_safetensors_bytes('{"__metadata__":{"format":"pt"}}', 32)
	split_at := lora_bytes.len / 2
	part1 := lora_bytes[..split_at]
	part2 := lora_bytes[split_at..]
	r_up1 := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=chunked_style.safetensors&offset=0&total_bytes=${lora_bytes.len}&is_last=0',
		part1))
	assert r_up1.status_code == 200
	assert r_up1.body.contains('"complete":false')
	assert r_up1.body.contains('"offset":${part1.len}')
	assert os.is_file(os.join_path(lora_dir, '.upload_chunked_style.safetensors.tmp'))
	assert !os.exists(os.join_path(lora_dir, 'chunked_style.safetensors'))

	// Offset mismatch rejected with HTTP 409 (and leaves valid partial upload intact).
	r_bad_off := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=chunked_style.safetensors&offset=${part1.len + 5}&total_bytes=${lora_bytes.len}&is_last=1',
		part2))
	assert r_bad_off.status_code == 409
	assert r_bad_off.body.contains('offset_mismatch')

	r_up2 := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=chunked_style.safetensors&offset=${part1.len}&total_bytes=${lora_bytes.len}&is_last=1',
		part2))
	assert r_up2.status_code == 200
	assert r_up2.body.contains('"complete":true')
	assert r_up2.body.contains('"kind":"lora"')
	assert r_up2.body.contains('"name":"chunked_style.safetensors"')
	assert r_up2.body.contains('"size_bytes":${lora_bytes.len}')
	assert r_up2.body.contains('"loras_count":1')
	assert os.is_file(os.join_path(lora_dir, 'chunked_style.safetensors'))
	assert !os.exists(os.join_path(lora_dir, '.upload_chunked_style.safetensors.tmp'))

	r_inv1 := h.handle(img_get('/v1/image/assets'))
	assert r_inv1.status_code == 200 && r_inv1.body.contains('"name":"chunked_style"')

	// 4. Single-shot model .safetensors upload returns detected arch (or "unknown").
	model_sf := build_valid_safetensors_bytes('{"model.diffusion_model.input_blocks.0.0.weight":{"dtype":"F16","shape":[1,1],"data_offsets":[0,2]}}',
		2)
	r_msf := h.handle(img_post_bytes('/v1/image/assets/upload?kind=model&filename=uploaded_single.safetensors&offset=0&total_bytes=${model_sf.len}&is_last=1',
		model_sf))
	assert r_msf.status_code == 200
	assert r_msf.body.contains('"complete":true')
	assert r_msf.body.contains('"arch":"')
	assert os.is_file(os.join_path(models_dir, 'uploaded_single.safetensors'))

	// 5. Corrupt .safetensors upload rejected HTTP 400 and .tmp deleted.
	mut bad_sf := []u8{len: 24, init: u8(0xff)}
	r_corrupt := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=corrupt.safetensors&offset=0&total_bytes=${bad_sf.len}&is_last=1',
		bad_sf))
	assert r_corrupt.status_code == 400
	assert r_corrupt.body.contains('invalid_safetensors')
	assert !os.exists(os.join_path(lora_dir, '.upload_corrupt.safetensors.tmp'))
	assert !os.exists(os.join_path(lora_dir, 'corrupt.safetensors'))

	// Non-object JSON header in .safetensors also rejected HTTP 400 and .tmp deleted.
	bad_json_hdr := build_valid_safetensors_bytes('[1,2,3]', 4)
	r_bad_hdr := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=badhdr.safetensors&offset=0&total_bytes=${bad_json_hdr.len}&is_last=1',
		bad_json_hdr))
	assert r_bad_hdr.status_code == 400
	assert !os.exists(os.join_path(lora_dir, '.upload_badhdr.safetensors.tmp'))

	// 6. Path traversal, hidden dotfiles, and disallowed extension rejected HTTP 400.
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=../evil.safetensors&offset=0&is_last=1',
		lora_bytes)).status_code == 400
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=..%2Fevil.safetensors&offset=0&is_last=1',
		lora_bytes)).status_code == 400
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=.hidden.safetensors&offset=0&is_last=1',
		lora_bytes)).status_code == 400
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=evil.sh&offset=0&is_last=1',
		'#!/bin/sh'.bytes())).status_code == 400
	assert h.handle(img_delete('/v1/image/assets?kind=lora&name=../evil.safetensors')).status_code == 400
	assert h.handle(img_delete('/v1/image/assets?kind=lora&name=.hidden.safetensors')).status_code == 400
	assert h.handle(img_delete('/v1/image/assets?kind=invalid&name=foo.safetensors')).status_code == 400

	// 7. Offset>0 without prior temp file rejected HTTP 409.
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=ghost.safetensors&offset=16&is_last=1',
		lora_bytes)).status_code == 409

	// 8. DELETE removes LoRA (by stripped stem or filename) and updates inventory.
	r_del_lora := h.handle(img_delete('/v1/image/assets?kind=lora&name=chunked_style'))
	assert r_del_lora.status_code == 200
	assert r_del_lora.body.contains('"ok":true')
	assert r_del_lora.body.contains('"loras_count":0')
	assert !os.exists(os.join_path(lora_dir, 'chunked_style.safetensors'))
	assert !h.handle(img_get('/v1/image/assets')).body.contains('chunked_style')

	// Deleting nonexistent asset returns HTTP 404.
	assert h.handle(img_delete('/v1/image/assets?kind=lora&name=missing.safetensors')).status_code == 404

	// 9. DELETE active loaded model unloads it cleanly first and updates inventory.
	r_del_active := h.handle(img_delete('/v1/image/assets?kind=model&name=qwen_mgmt_a'))
	assert r_del_active.status_code == 200
	assert r_del_active.body.contains('"unloaded_active":true')
	assert !os.exists(m1)
	r_inv2 := h.handle(img_get('/v1/image/assets'))
	assert r_inv2.status_code == 200
	assert r_inv2.body.contains('"active_model":""')
	assert !r_inv2.body.contains('qwen_mgmt_a')

	// 10. Clean up uploaded single-file model via DELETE too.
	r_del_sf := h.handle(img_delete('/v1/image/assets?kind=model&name=uploaded_single.safetensors'))
	assert r_del_sf.status_code == 200
	assert r_del_sf.body.contains('"models_count":0')
	assert !os.exists(os.join_path(models_dir, 'uploaded_single.safetensors'))
}

fn test_image_api_ext_options_progress_interrupt_and_validation() {
	root := os.join_path(os.temp_dir(), 'esv_img_ext_${os.getpid()}')
	os.rmdir_all(root) or {}
	models_dir := os.join_path(root, 'models')
	lora_dir := os.join_path(root, 'loras')
	emb_dir := os.join_path(root, 'embeddings')
	cn_dir := os.join_path(root, 'controlnets')
	os.mkdir_all(models_dir) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(emb_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer { os.rmdir_all(root) or {} }
	os.write_file_array(os.join_path(lora_dir, 'film_grain.safetensors'), build_valid_safetensors_bytes('{"__metadata__":{"format":"pt"}}',
		8)) or { panic(err) }
	os.write_file_array(os.join_path(emb_dir, 'soft_glow.safetensors'), build_valid_safetensors_bytes('{"__metadata__":{"format":"pt"}}',
		8)) or { panic(err) }
	os.write_file_array(os.join_path(cn_dir, 'depth_v1.safetensors'), build_valid_safetensors_bytes('{"__metadata__":{"format":"pt"}}',
		8)) or { panic(err) }

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		embeddings_dir:         emb_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      1024 * 1024
		lora_cache_bytes:       64 * 1024
		controlnet_cache_bytes: 64 * 1024
	})
	eng.register_pipeline_components('qwen_ext', .qwen_image_21, RouteTestTE{}, RouteTestBackbone{
		kind: .qwen_image_21
	}, RouteTestVae{}) or { panic(err) }
	eng.refresh_assets() or { panic(err) }
	_, mut h := img_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	admin.configure_image_asset_dirs_on(mut h.image_st.image_state, models_dir, lora_dir, emb_dir, cn_dir)
	image_routes.reset_image_runtime_options(mut h.image_st)
	defer {
		image_routes.reset_image_runtime_options(mut h.image_st)
		image_routes.clear_image_engine(mut h.image_st)
	}

	_, png_b64 := img_make_fixture_png_b64()

	// 1. GET/POST /sdapi/v1/options stateless round-trip + strict rejection.
	r_opt0 := h.handle(img_get('/sdapi/v1/options'))
	assert r_opt0.status_code == 200
	assert (r_opt0.header.get(.cache_control) or { '' }) == 'no-store'
	assert r_opt0.body.contains('"clip_skip":0')
	assert r_opt0.body.contains('"guidance_mode":"cfg"')
	assert r_opt0.body.contains('"cache_mode":"none"')
	assert r_opt0.body.contains('"attn_backend":"fa3_bf16"')
	assert r_opt0.body.contains('"stateless":true')

	r_opt1 := h.handle(img_post('/sdapi/v1/options', '{"clip_skip":2,"sampler":"dpmpp_2m_sde","attn_backend":"sage2","guidance_mode":"apg","cache_mode":"teacache","rescale_phi":0.5,"enforce_zero_snr":true,"edm_precond":true,"use_hadamard":true,"quant_mode":"fp8"}'))
	assert r_opt1.status_code == 200
	assert r_opt1.body.contains('"clip_skip":2')
	assert r_opt1.body.contains('"sampler":"dpmpp_2m_sde"')
	assert r_opt1.body.contains('"attn_backend":"sage2"')
	assert r_opt1.body.contains('"guidance_mode":"apg"')
	assert r_opt1.body.contains('"cache_mode":"teacache"')
	assert r_opt1.body.contains('"enforce_zero_snr":true')
	assert r_opt1.body.contains('"edm_precond":true')
	assert r_opt1.body.contains('"use_hadamard":true')
	assert r_opt1.body.contains('"quant_mode":"fp8"')

	// Invalid option values must return 400 and leave stored defaults intact.
	assert h.handle(img_post('/sdapi/v1/options', '{"clip_skip":99}')).status_code == 400
	assert h.handle(img_post('/sdapi/v1/options', '{"guidance_mode":"bogus"}')).status_code == 400
	assert h.handle(img_post('/sdapi/v1/options', '{"cache_mode":"bogus"}')).status_code == 400
	assert h.handle(img_post('/sdapi/v1/options', '{"attn_backend":"bogus"}')).status_code == 400
	assert h.handle(img_post('/sdapi/v1/options', '{"rescale_phi":1.5}')).status_code == 400
	assert h.handle(img_post('/sdapi/v1/options', '{"quant_mode":"invalid"}')).status_code == 400
	assert image_routes.get_image_runtime_options(mut h.image_st).clip_skip == 2
	assert image_routes.get_image_runtime_options(mut h.image_st).sampler == .dpmpp_2m_sde

	// 2. Progress snapshot & cooperative interrupt flag lifecycle.
	assert !image_routes.is_image_gen_interrupted(mut h.image_st)
	image_routes.set_image_gen_progress(mut h.image_st, true, 3, 10, 4.25)
	r_prog := h.handle(img_get('/sdapi/v1/progress'))
	assert r_prog.status_code == 200
	assert (r_prog.header.get(.cache_control) or { '' }) == 'no-store'
	assert r_prog.body.contains('"active":true')
	assert r_prog.body.contains('"step":3')
	assert r_prog.body.contains('"total_steps":10')
	assert r_prog.body.contains('"progress":0.3000')
	assert r_prog.body.contains('"interrupted":false')

	r_int := h.handle(img_post('/sdapi/v1/interrupt', '{}'))
	assert r_int.status_code == 200
	assert (r_int.header.get(.cache_control) or { '' }) == 'no-store'
	assert image_routes.is_image_gen_interrupted(mut h.image_st)
	assert h.handle(img_get('/sdapi/v1/progress')).body.contains('"interrupted":true')
	image_routes.clear_image_gen_interrupt(mut h.image_st)
	assert !image_routes.is_image_gen_interrupted(mut h.image_st)
	assert h.handle(img_get('/sdapi/v1/progress')).body.contains('"interrupted":false')
	assert h.handle(img_get('/sdapi/v1/interrupt')).status_code == 405

	// 3. GET /sdapi/v1/extra-networks lists loras, embeddings, controlnets/adapters.
	r_en := h.handle(img_get('/sdapi/v1/extra-networks'))
	assert r_en.status_code == 200
	assert (r_en.header.get(.cache_control) or { '' }) == 'no-store'
	assert r_en.body.contains('film_grain')
	assert r_en.body.contains('soft_glow')
	assert r_en.body.contains('depth_v1')
	assert r_en.body.contains('"stateless":true')

	// 4. Advanced JSON parsing (guidance/cache/attn/adapters/new samplers) + strict rejections.
	r_adv := h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"arch sketch","width":64,"height":64,"steps":2,"sampler":"ddim","clip_skip":1,"rescale_phi":0.3,"guidance_mode":"nag","nag_scale":2.0,"nag_tau":1.5,"nag_alpha":0.7,"pag_scale":1.2,"zero_init_steps":1,"apg_momentum":-0.2,"apg_norm_threshold":10.0,"apg_parallel_weight":0.5,"enforce_zero_snr":true,"edm_precond":true,"cache_mode":"taylorseer","cache_thresh":0.1,"cache_order":2,"cache_interval":3,"attn_backend":"fa3_fp8","use_hadamard":true,"quant_mode":"exl3","t2i_adapters":[{"name":"depth_t2i","scale":0.8}],"ip_adapters":[{"path":"ip.safetensors","scale":0.6}],"control_lora":{"name":"clora_canny","scale":0.9}}'))
	assert r_adv.status_code == 200
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"ip_adapters":[{"path":"/tmp/ip.safetensors","scale":0.6}]}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"ip_adapters":[{"path":"../escape.safetensors","scale":0.6}]}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"ip_adapters":[{"path":"ip.bin","scale":0.6}]}')).status_code == 400
	assert r_adv.body.contains('"stateless":true')
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"guidance_mode":"nope"}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"cache_mode":"nope"}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"attn_backend":"nope"}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"t2i_adapters":[{"scale":1.0}]}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"ip_adapters":[{"name":"a","scale":9.0}]}')).status_code == 400
	assert h.handle(img_post('/v1/images/generations', '{"model":"qwen_ext","prompt":"x","width":64,"height":64,"steps":2,"control_lora":[{"name":"a","start_step":0.8,"end_step":0.2}]}')).status_code == 400

	// A1111 sampler name parsing for new samplers.
	assert image_routes.parse_a1111_sampler_name('DPM++ 2M SDE Karras') == .dpmpp_2m_sde
	assert image_routes.parse_a1111_sampler_name('DDIM') == .ddim

	// 5. /v1/image/preprocess routes mlsd & normal_from_depth, default-DENY 400 for neural-only without weights.
	r_mlsd := h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_b64}","preprocessor":"mlsd","mlsd_grad_thresh":0.05,"mlsd_min_len":6.0}'))
	assert r_mlsd.status_code == 200
	assert (r_mlsd.header.get(.cache_control) or { '' }) == 'no-store'

	r_norm_d := h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_b64}","preprocessor":"normal","normal_from_depth":true,"normal_strength":1.5}'))
	assert r_norm_d.status_code == 200
	assert (r_norm_d.header.get(.cache_control) or { '' }) == 'no-store'

	for neural_mode in ['depth', 'openpose', 'seg', 'normal'] {
		r_deny := h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_b64}","preprocessor":"${neural_mode}"}'))
		assert r_deny.status_code == 400, 'expected default-DENY 400 for ${neural_mode}'
		assert r_deny.body.contains('safetensors'), 'error must name required safetensors weights for ${neural_mode}'
	}

	// 6. UI controls present for new samplers/guidance/cache/attn/adapters/preprocs/interrupt.
	html := admin.admin_html()
	js := img_test_studio_js()
	assert html.contains('value="dpmpp_2m_sde"')
	assert html.contains('value="ddim"')
	assert html.contains('id="img_clip_skip"')
	assert html.contains('id="img_rescale_phi"')
	assert html.contains('id="img_guidance_mode"')
	assert html.contains('id="img_cache_mode"')
	assert html.contains('id="img_attn_backend"')
	assert html.contains('value="mlsd"')
	assert html.contains('value="openpose"')
	assert html.contains('id="img_t2i_adapter"')
	assert html.contains('id="img_ip_adapter"')
	assert html.contains('id="img_control_lora"')
	assert html.contains('id="img_interrupt_btn"')
	assert html.contains('id="img_progress_txt"')
	assert js.contains('/sdapi/v1/interrupt')
	assert js.contains('/sdapi/v1/progress')
}

fn test_rev5_security_auth_upload_and_health_snapshot() {
	root := os.join_path(os.temp_dir(), 'esv_img_rev5_${os.getpid()}')
	os.rmdir_all(root) or {}
	models_dir := os.join_path(root, 'models')
	lora_dir := os.join_path(root, 'loras')
	emb_dir := os.join_path(root, 'embeddings')
	cn_dir := os.join_path(root, 'controlnets')
	os.mkdir_all(models_dir) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(emb_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer { os.rmdir_all(root) or {} }
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		embeddings_dir:         emb_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      1024 * 1024
		lora_cache_bytes:       64 * 1024
		controlnet_cache_bytes: 64 * 1024
	})
	eng.register_pipeline_components('qwen_sec', .qwen_image_21, RouteTestTE{}, RouteTestBackbone{
		kind: .qwen_image_21
	}, RouteTestVae{}) or { panic(err) }
	eng.refresh_assets() or { panic(err) }
	_, mut h := img_new_handler()
	mut st := h.image_st.image_state
	image_routes.configure_image_engine_with_opts(mut st, mut eng, image_routes.ImageWatchdogOptions{})
	admin.configure_image_asset_dirs_on(mut st, models_dir, lora_dir, emb_dir, cn_dir)
	defer {
		image_routes.reset_image_runtime_options(mut h.image_st)
		image_routes.clear_image_engine(mut h.image_st)
	}

	// 1. Health snapshot does NOT acquire st.mu (would deadlock on same thread if it did).
	st.mu.@lock()
	assert image_routes.image_engine_is_active(mut h.image_st)
	assert image_routes.image_engine_health_json(mut h.image_st).contains('"enabled":true')
	st.mu.unlock()

	// 2. Scoped API key enforcement: .read DENIED (403) on mutating/admin/inference routes, .admin ALLOWED.
	mut store := security.new_scoped_api_key_store()
	store.register_key('read-key-123', [.read], 'reader')
	store.register_key('admin-key-456', [.admin], 'admin')
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut ah := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		scoped_auth: store
	})
	image_routes.configure_image_engine_with_opts(mut ah.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	admin.configure_image_asset_dirs_on(mut ah.image_st.image_state, models_dir, lora_dir, emb_dir, cn_dir)
	defer { image_routes.clear_image_engine(mut ah.image_st) }
	auth_req := fn (method http.Method, url string, body string, key string) http.Request {
		mut hdr := http.new_header(key: .authorization, value: 'Bearer ${key}')
		hdr.set(.content_type, 'application/json')
		return http.Request{
			method: method
			url:    url
			header: hdr
			data:   body
		}
	}
	for url in ['/v1/image/models', '/v1/image/assets', '/sdapi/v1/options', '/sdapi/v1/progress',
		'/sdapi/v1/extra-networks'] {
		assert ah.handle(auth_req(.get, url, '', 'read-key-123')).status_code == 200, 'read key should GET ${url}'
	}
	denied_routes := [
		[http.Method.delete.str(), '/v1/image/assets?kind=lora&name=foo.safetensors', ''],
		[http.Method.post.str(),
			'/v1/image/assets/upload?kind=lora&filename=foo.safetensors&offset=0&is_last=1', '{}'],
		[http.Method.delete.str(),
			'/v1/image/assets/upload?kind=lora&filename=foo.safetensors&upload_id=abc', ''],
		[http.Method.post.str(), '/v1/image/models/load', '{"model":"qwen_sec"}'],
		[http.Method.post.str(), '/v1/image/models/unload', '{}'],
		[http.Method.post.str(), '/v1/image/refresh', '{}'],
		[http.Method.post.str(), '/sdapi/v1/options', '{"clip_skip":1}'],
		[http.Method.post.str(), '/sdapi/v1/interrupt', '{}'],
		[http.Method.post.str(), '/v1/images/generations',
			'{"model":"qwen_sec","prompt":"hi","width":64,"height":64,"steps":1}'],
		[http.Method.post.str(), '/v1/images/edits', '{"model":"qwen_sec","prompt":"hi"}'],
		[http.Method.post.str(), '/v1/image/preprocess', '{}'],
		[http.Method.post.str(), '/sdapi/v1/txt2img', '{"prompt":"hi"}'],
		[http.Method.post.str(), '/sdapi/v1/img2img', '{"prompt":"hi"}'],
	]
	for entry in denied_routes {
		m := match entry[0] {
			'DELETE' { http.Method.delete }
			else { http.Method.post }
		}
		assert ah.handle(auth_req(m, entry[1], entry[2], 'read-key-123')).status_code == 403, 'read key must be 403 on ${entry[0]} ${entry[1]}'
	}
	assert ah.handle(auth_req(.post, '/v1/image/refresh', '{}', 'admin-key-456')).status_code == 200
	assert ah.handle(auth_req(.post, '/sdapi/v1/options', '{"clip_skip":1}', 'admin-key-456')).status_code == 200
	assert ah.handle(auth_req(.post, '/sdapi/v1/interrupt', '{}', 'admin-key-456')).status_code == 200
	assert ah.handle(auth_req(.post, '/v1/image/models/load', '{"model":"qwen_sec"}', 'admin-key-456')).status_code == 200
	assert ah.handle(auth_req(.post, '/v1/image/models/unload', '{"model":"qwen_sec"}', 'admin-key-456')).status_code == 200
	assert ah.handle(auth_req(.post, '/v1/images/generations', '{"model":"qwen_sec","prompt":"ok","width":64,"height":64,"steps":1}',
		'admin-key-456')).status_code == 200

	// 3. Upload overflow/bounds/basename guards, session isolation, cancel cleanup, and committed/deleted flags.
	sf := build_valid_safetensors_bytes('{"__metadata__":{"format":"pt"}}', 16)
	split := sf.len / 2

	// Overflow and >64 GiB cap rejected with 400.
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=ovf.safetensors&offset=0&total_bytes=18446744073709551615&is_last=0',
		sf[..split])).status_code == 400
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=big.safetensors&offset=0&total_bytes=68719476737&is_last=0',
		sf[..split])).status_code == 400
	// offset + chunk_len > total_bytes rejected with 400.
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=oob.safetensors&offset=10&total_bytes=12&is_last=1',
		sf)).status_code == 400
	// Leading hyphen and >255 byte filename rejected with 400.
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=-bad.safetensors&offset=0&is_last=1',
		sf)).status_code == 400
	long_name := 'a'.repeat(250) + '.safetensors'
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=${long_name}&offset=0&is_last=1',
		sf)).status_code == 400

	// Two concurrent sessions with distinct upload_id do not clobber each other.
	r_s1 := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=shared.safetensors&upload_id=sess_a&offset=0&total_bytes=${sf.len}&is_last=0',
		sf[..split]))
	r_s2 := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=shared.safetensors&upload_id=sess_b&offset=0&total_bytes=${sf.len}&is_last=0',
		sf[..split]))
	assert r_s1.status_code == 200 && r_s1.body.contains('"upload_id":"sess_a"')
	assert r_s2.status_code == 200 && r_s2.body.contains('"upload_id":"sess_b"')
	assert os.is_file(os.join_path(lora_dir, '.upload_sess_a_shared.safetensors.tmp'))
	assert os.is_file(os.join_path(lora_dir, '.upload_sess_b_shared.safetensors.tmp'))

	// Cancel removes sess_b temp file while leaving sess_a intact.
	r_can := h.handle(img_delete('/v1/image/assets/upload?kind=lora&filename=shared.safetensors&upload_id=sess_b'))
	assert r_can.status_code == 200 && r_can.body.contains('"cancelled":true')
	assert !os.exists(os.join_path(lora_dir, '.upload_sess_b_shared.safetensors.tmp'))
	assert os.is_file(os.join_path(lora_dir, '.upload_sess_a_shared.safetensors.tmp'))

	r_done := h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=shared.safetensors&upload_id=sess_a&offset=${split}&total_bytes=${sf.len}&is_last=1',
		sf[split..]))
	assert r_done.status_code == 200 && r_done.body.contains('"committed":true')

	// Legacy concurrent offset=0 without upload_id rejected 409.
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=leg.safetensors&offset=0&total_bytes=${sf.len}&is_last=0',
		sf[..split])).status_code == 200
	assert h.handle(img_post_bytes('/v1/image/assets/upload?kind=lora&filename=leg.safetensors&offset=0&total_bytes=${sf.len}&is_last=0',
		sf[..split])).status_code == 409
	assert h.handle(img_delete('/v1/image/assets/upload?kind=lora&filename=leg.safetensors')).status_code == 200

	// DELETE returns "deleted":true and "refresh_errors":[...].
	r_del := h.handle(img_delete('/v1/image/assets?kind=lora&name=shared.safetensors'))
	assert r_del.status_code == 200 && r_del.body.contains('"deleted":true')
	assert r_del.body.contains('"refresh_errors":[')

	// 4. Strict multipart boundary matching rejects missing closing terminator / missing CRLF.
	if _ := image_routes.parse_multipart_form('--bnd\r\nContent-Disposition: form-data; name="a"\r\n\r\n1\r\n',
		'multipart/form-data; boundary=bnd') {
		assert false, 'missing closing boundary must fail'
	}
	if _ := image_routes.parse_multipart_form('--bndXYZ\r\nContent-Disposition: form-data; name="a"\r\n\r\n1\r\n--bnd--',
		'multipart/form-data; boundary=bnd') {
		assert false, 'missing CRLF after boundary must fail'
	}

	// 5. Embedded admin.js contains upload_id cancel cleanup and MIME/format allowlists.
	js := img_test_studio_js()
	assert js.contains('imgStudioSafeMime')
	assert js.contains('imgStudioSafeFmt')
	assert js.contains("method: 'DELETE'")
	assert js.contains('X-Upload-Id')
}

fn test_close_all_image_routes_callbacks_watchdog_reaper_and_filenames() {
	root := os.join_path(os.temp_dir(), 'esv_img_close_all_${os.getpid()}')
	outside_dir := os.join_path(os.temp_dir(), 'esv_img_outside_${os.getpid()}')
	os.rmdir_all(root) or {}
	os.rmdir_all(outside_dir) or {}
	models_dir := os.join_path(root, 'models')
	lora_dir := os.join_path(root, 'loras')
	emb_dir := os.join_path(root, 'embeddings')
	cn_dir := os.join_path(root, 'controlnets')
	os.mkdir_all(models_dir) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(emb_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	os.mkdir_all(outside_dir) or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
		os.rmdir_all(outside_dir) or {}
	}

	// 1. Startup stale .tmp reaper: reaps orphaned .upload_*.tmp inside configured roots only,
	//    ignores symlinks, non-upload files, and files outside configured roots.
	stale_lora := os.join_path(lora_dir, '.upload_orphan_a.safetensors.tmp')
	stale_model := os.join_path(models_dir, '.upload_sess9_m.safetensors.tmp')
	keep_asset := os.join_path(lora_dir, 'keep.safetensors')
	keep_other_tmp := os.join_path(lora_dir, 'unrelated.tmp')
	outside_tmp := os.join_path(outside_dir, '.upload_outside.safetensors.tmp')
	symlink_tmp := os.join_path(lora_dir, '.upload_symlink.safetensors.tmp')
	os.write_file(stale_lora, 'partial1') or { panic(err) }
	os.write_file(stale_model, 'partial2') or { panic(err) }
	os.write_file_array(keep_asset, build_valid_safetensors_bytes('{"__metadata__":{"format":"pt"}}',
		8)) or { panic(err) }
	os.write_file(keep_other_tmp, 'keepme') or { panic(err) }
	os.write_file(outside_tmp, 'outside') or { panic(err) }
	os.symlink(outside_tmp, symlink_tmp) or { panic(err) }

	// Track one in-flight upload so the reaper preserves it.
	inflight_tmp := os.join_path(cn_dir, '.upload_live1_cn.safetensors.tmp')
	os.write_file(inflight_tmp, 'live') or { panic(err) }
	mut st := &image_routes.ImageServerState{}
	mut irh := &image_routes.ImageRoutesHandler{ image_state: st }
	defer {
		image_routes.reset_image_runtime_options(mut irh)
		image_routes.clear_image_engine(mut irh)
	}
	st.upload_mu.@lock()
	st.upload_tmp_by_id['live1'] = inflight_tmp
	st.upload_mu.unlock()

	admin.configure_image_asset_dirs_on(mut st, models_dir, lora_dir, emb_dir, cn_dir)
	assert !os.exists(stale_lora)
	assert !os.exists(stale_model)
	assert os.is_file(keep_asset)
	assert os.is_file(keep_other_tmp)
	assert os.is_file(outside_tmp)
	assert os.is_link(symlink_tmp)
	assert os.is_file(inflight_tmp)
	// Clean tracked temp entry after asserting preservation.
	st.upload_mu.@lock()
	st.upload_tmp_by_id.delete('live1')
	st.upload_mu.unlock()
	assert image_routes.reap_stale_upload_tmps_on(mut st) == 1
	assert !os.exists(inflight_tmp)

	// 2. ASCII-safe filename enforcement rejects homoglyphs, bidi overrides, zero-width chars,
	//    fullwidth chars, and unsafe ASCII punctuation; accepts safe ASCII names.
	bad_names := [
		'\u0430style.safetensors', // Cyrillic small a
		'\u03bfp.safetensors', // Greek small omicron
		'\u202eabc.safetensors', // RTL override
		'a\u200bb.safetensors', // zero-width space
		'\ufefflead.safetensors', // BOM
		'\uff41.safetensors', // fullwidth a
		'<script>.safetensors',
		'bad;name.safetensors',
		'bad:name.safetensors',
	]
	for bad in bad_names {
		if _ := admin.validate_safe_asset_basename(bad) {
			assert false, 'expected unsafe/non-ASCII filename rejected'
		}
	}
	assert (admin.validate_safe_asset_basename('my_lora-v1+2.safetensors') or { '' }) == 'my_lora-v1+2.safetensors'
	assert (admin.validate_safe_asset_basename('style pack.safetensors') or { '' }) == 'style pack.safetensors'

	// 3. Engine callback wiring, cooperative interrupt, progress updates, and bounded <=30s watchdog.
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		embeddings_dir:         emb_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      1024 * 1024
		lora_cache_bytes:       64 * 1024
		controlnet_cache_bytes: 64 * 1024
	})
	raw_png, png_b64 := img_make_fixture_png_b64()
	eng.register_backend('slow_cb_model', engine.RegisteredBackend{
		arch:        .qwen_image_21
		generate_fn: fn [raw_png] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = plan
			_ = init_image
			_ = mask
			_ = control_maps
			_ = strength
			_ = mask_feather
			// Bounded 4ms monotonic spin (no sleep) so the 2ms watchdog deterministically fires.
			start := time.sys_mono_now()
			for time.sys_mono_now() - start < 4_000_000 {
			}
			return core.EncodedImage{
				data:      raw_png.clone()
				mime_type: 'image/png'
				width:     64
				height:    64
				channels:  4
				seed:      seed
			}
		}
	}) or { panic(err) }
	_, mut h := img_new_handler()
	mut cancel_st := h.image_st
	eng.register_backend('cancel_mid_model', engine.RegisteredBackend{
		arch:        .qwen_image_21
		generate_fn: fn [raw_png, mut cancel_st] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = plan
			_ = init_image
			_ = mask
			_ = control_maps
			_ = strength
			_ = mask_feather
			image_routes.request_image_gen_interrupt(mut cancel_st)
			return core.EncodedImage{
				data:      raw_png.clone()
				mime_type: 'image/png'
				width:     64
				height:    64
				channels:  4
				seed:      seed
			}
		}
	}) or { panic(err) }
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	image_routes.reset_image_runtime_options(mut h.image_st)

	// Watchdog bounds checks: strictly [1, 30000].
	assert image_routes.get_image_gen_timeout_ms(mut h.image_st) == image_routes.default_image_gen_timeout_ms
	if _ := h.image_st.set_gen_timeout_ms(0) {
		assert false, 'timeout_ms=0 must be rejected'
	}
	if _ := h.image_st.set_gen_timeout_ms(image_routes.max_image_gen_timeout_ms + 1) {
		assert false, 'timeout_ms > max must be rejected'
	}

	// Idle stale interrupt is cleared at request start so it never poisons the next generation.
	image_routes.request_image_gen_interrupt(mut h.image_st)
	r_idle_ok := h.handle(img_post('/v1/images/generations', '{"model":"slow_cb_model","prompt":"after idle interrupt","width":64,"height":64,"steps":1,"n":1}'))
	assert r_idle_ok.status_code == 200
	assert !image_routes.is_image_gen_interrupted(mut h.image_st)

	// Mid-batch cooperative interrupt cancels generate via wired engine.set_callbacks and clears for next run.
	r_can := h.handle(img_post('/v1/images/generations', '{"model":"cancel_mid_model","prompt":"cancel me","width":64,"height":64,"steps":1,"n":2}'))
	assert r_can.status_code == 409 && r_can.body.contains('image_generation_cancelled')
	assert !image_routes.is_image_gen_interrupted(mut h.image_st)

	// Normal generation succeeds and progress callback settles to active=false, step=1, total_steps=1.
	r_ok := h.handle(img_post('/v1/images/generations', '{"model":"slow_cb_model","prompt":"ok","width":64,"height":64,"steps":1,"n":1,"response_format":"data_uri"}'))
	assert r_ok.status_code == 200
	prog := image_routes.get_image_gen_progress(mut h.image_st)
	assert !prog.active && prog.step == 1 && prog.total_steps == 1
	// Single-pass b64 reuse: data URI matches b64_json identically, pixels match fixture,
	// and generated PNG carries embedded CRC-valid tEXt parameters metadata.
	r_ok_map := (json2.decode[json2.Any](r_ok.body) or { panic(err) }).as_map()
	r_ok_d0 := (r_ok_map['data'] or { panic('missing data') }).as_array()[0].as_map()
	got_b64 := (r_ok_d0['b64_json'] or { panic('missing b64_json') }).str()
	got_url := (r_ok_d0['url'] or { panic('missing url') }).str()
	assert got_b64.len > 0
	assert got_url == 'data:image/png;base64,${got_b64}'
	got_png := base64.decode(got_b64)
	exp_px := imaging.decode_png(raw_png) or { panic(err) }
	got_px := imaging.decode_png(got_png) or { panic(err) }
	assert got_px.pixels == exp_px.pixels
	assert got_png.bytestr().contains('tEXtparameters\x00ok')

	// Bounded watchdog timeout fires on both generate (n=2, checked between images) and edit.
	h.image_st.set_gen_timeout_ms(2) or { panic(err) }
	r_to := h.handle(img_post('/v1/images/generations', '{"model":"slow_cb_model","prompt":"too slow","width":64,"height":64,"steps":1,"n":2}'))
	assert r_to.status_code == 408 && r_to.body.contains('image_generation_timeout')
	assert !image_routes.is_image_gen_interrupted(mut h.image_st)

	r_edit_to := h.handle(img_post('/v1/images/edits', '{"model":"slow_cb_model","prompt":"slow edit","image_b64":"${png_b64}","width":64,"height":64,"steps":1}'))
	assert r_edit_to.status_code == 408 && r_edit_to.body.contains('image_generation_timeout')
	assert !image_routes.is_image_gen_interrupted(mut h.image_st)

	h.image_st.set_gen_timeout_ms(image_routes.default_image_gen_timeout_ms) or { panic(err) }
	assert h.handle(img_post('/v1/images/generations', '{"model":"slow_cb_model","prompt":"recovered","width":64,"height":64,"steps":1,"n":1}')).status_code == 200

	// 4. DELETE of LoRA, ControlNet, and embedding invokes evict_adapter + refresh_assets so live caches clear immediately.
	ev_lora := os.join_path(lora_dir, 'evict_me.safetensors')
	ev_cn := os.join_path(cn_dir, 'evict_cn.safetensors')
	ev_emb := os.join_path(emb_dir, 'evict_emb.safetensors')
	lora_hdr := '{"transformer.blocks.0.attn.to_q.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},"transformer.blocks.0.attn.to_q.lora_B.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[4,8]}}'
	sf_bytes := build_valid_safetensors_bytes(lora_hdr, 8)
	os.write_file_array(ev_lora, sf_bytes) or { panic(err) }
	os.write_file_array(ev_cn, sf_bytes) or { panic(err) }
	os.write_file_array(ev_emb, sf_bytes) or { panic(err) }
	eng.refresh_assets() or { panic(err) }
	eng.touch_lora('evict_me') or { panic(err) }
	eng.touch_controlnet('evict_cn') or { panic(err) }
	assert eng.list_loras().any(it.name == 'evict_me' && it.cached)
	assert eng.list_controlnets().any(it.name == 'evict_cn' && it.cached)

	assert h.handle(img_delete('/v1/image/assets?kind=lora&name=evict_me')).status_code == 200
	assert h.handle(img_delete('/v1/image/assets?kind=controlnet&name=evict_cn')).status_code == 200
	assert h.handle(img_delete('/v1/image/assets?kind=embedding&name=evict_emb')).status_code == 200
	assert !eng.list_loras().any(it.name == 'evict_me')
	assert !eng.list_controlnets().any(it.name == 'evict_cn')
	assert !eng.list_embeddings().any(it.name == 'evict_emb')

	// Re-adding the same LoRA/ControlNet name starts uncached (proving LRU/cache entry was actually evicted, not just unlisted).
	os.write_file_array(ev_lora, sf_bytes) or { panic(err) }
	os.write_file_array(ev_cn, sf_bytes) or { panic(err) }
	eng.refresh_assets() or { panic(err) }
	assert eng.list_loras().any(it.name == 'evict_me' && !it.cached)
	assert eng.list_controlnets().any(it.name == 'evict_cn' && !it.cached)
}

fn test_image_recommended_defaults_and_override_preservation() {
	mut irh := &image_routes.ImageRoutesHandler{}
	image_routes.clear_image_engine(mut irh)
	image_routes.reset_image_runtime_options(mut irh)

	d_sd15 := image_routes.recommended_image_defaults('sd15', 'sd15')
	assert d_sd15.width == 512 && d_sd15.height == 512 && d_sd15.steps == 20
	assert d_sd15.cfg_scale == 7.0 && d_sd15.sampler == .dpmpp_2m && d_sd15.scheduler == .karras

	d_sd15_h := image_routes.recommended_image_defaults('sd15-hyper', 'sd15')
	assert d_sd15_h.width == 512 && d_sd15_h.height == 512 && d_sd15_h.steps == 8
	assert d_sd15_h.cfg_scale == 2.0 && d_sd15_h.sampler == .dpmpp_2m
		&& d_sd15_h.scheduler == .karras

	d_sdxl := image_routes.recommended_image_defaults('sdxl-base', 'sdxl')
	assert d_sdxl.width == 1024 && d_sdxl.height == 1024 && d_sdxl.steps == 25
	assert d_sdxl.cfg_scale == 7.0 && d_sdxl.sampler == .dpmpp_2m && d_sdxl.scheduler == .karras

	d_sdxl_l := image_routes.recommended_image_defaults('SDXL-Lightning', 'sdxl')
	assert d_sdxl_l.width == 1024 && d_sdxl_l.height == 1024 && d_sdxl_l.steps == 6
	assert d_sdxl_l.cfg_scale == 2.0 && d_sdxl_l.sampler == .dpmpp_2m
		&& d_sdxl_l.scheduler == .karras

	d_qwen := image_routes.recommended_image_defaults('qwen_image_21', 'qwen_image_21')
	assert d_qwen.width == 1024 && d_qwen.height == 1024 && d_qwen.steps == 28
	assert d_qwen.cfg_scale == 4.0 && d_qwen.sampler == .euler
		&& d_qwen.scheduler == .flow_match

	d_qwen_t := image_routes.recommended_image_defaults('qwen_image_21_turbo', 'qwen_image_21')
	assert d_qwen_t.steps == 8 && d_qwen_t.cfg_scale == 1.0 && d_qwen_t.sampler == .euler
		&& d_qwen_t.scheduler == .flow_match_turbo

	d_flux1 := image_routes.recommended_image_defaults('flux1-dev', 'flux1')
	assert d_flux1.steps == 20 && d_flux1.cfg_scale == 3.5 && d_flux1.scheduler == .flow_match

	d_flux1_s := image_routes.recommended_image_defaults('flux1-schnell', 'flux1')
	assert d_flux1_s.steps == 4 && d_flux1_s.cfg_scale == 1.0
		&& d_flux1_s.scheduler == .flow_match

	d_klein := image_routes.recommended_image_defaults('flux3_klein_5bit', 'flux3_klein')
	assert d_klein.steps == 4 && d_klein.cfg_scale == 1.0
		&& d_klein.scheduler == .flow_map_klein

	d_sd35 := image_routes.recommended_image_defaults('sd35-large', 'sd35')
	assert d_sd35.steps == 28 && d_sd35.cfg_scale == 4.5 && d_sd35.scheduler == .flow_match

	d_sd35_t := image_routes.recommended_image_defaults('sd35-turbo', 'sd35')
	assert d_sd35_t.steps == 4 && d_sd35_t.cfg_scale == 1.0 && d_sd35_t.scheduler == .flow_match

	// Verify shared JSON contract serializer output.
	j_sd15 := image_routes.recommended_defaults_json(&d_sd15)
	assert j_sd15.contains('"width":512,"height":512,"steps":20,"cfg_scale":7.00')
	assert j_sd15.contains('"sampler":"dpmpp_2m","scheduler":"karras","is_distilled":false')
	assert j_sd15.contains('"native_base_px":512') && j_sd15.contains('"valid_schedulers":[')
	assert j_sd15.contains('"supports_clip_skip":${d_sd15.supports_clip_skip}')
	j_qwen_t := image_routes.recommended_defaults_json(&d_qwen_t)
	assert j_qwen_t.contains('"steps":8,"cfg_scale":1.00')
	assert j_qwen_t.contains('"scheduler":"flow_match_turbo","is_distilled":true')

	// Verify OpenAI parser resolves omitted params from model name/arch.
	m_sd15 := infra.decode_json_object('{"model":"sd15-hyper","prompt":"tree"}') or { panic(err) }
	mut irh_s15 := image_routes.ImageRoutesHandler{}
	req_sd15 := image_routes.parse_openai_image_gen_request_with_state(mut irh_s15, m_sd15, '') or { panic(err) }
	assert req_sd15.width == 512 && req_sd15.height == 512 && req_sd15.steps == 8
	assert req_sd15.cfg_scale == 2.0 && req_sd15.sampler == .dpmpp_2m
		&& req_sd15.scheduler == .karras

	// Verify explicit overrides are NEVER clobbered.
	m_ov := infra.decode_json_object('{"model":"sd15-hyper","prompt":"tree","size":"768x512","steps":15,"cfg_scale":4.5,"sampler":"ddim","scheduler":"ddim"}') or {
		panic(err)
	}
	mut irh_ov := image_routes.ImageRoutesHandler{}
	req_ov := image_routes.parse_openai_image_gen_request_with_state(mut irh_ov, m_ov, '') or { panic(err) }
	assert req_ov.width == 768 && req_ov.height == 512 && req_ov.steps == 15
	assert req_ov.cfg_scale == 4.5 && req_ov.sampler == .ddim && req_ov.scheduler == .ddim

	// Verify A1111 parser uses the same defaults when omitted and preserves overrides.
	a_sdxl := infra.decode_json_object('{"model":"sdxl-lightning","prompt":"city"}') or { panic(err) }
	mut irh_a := image_routes.ImageRoutesHandler{}
	req_a := image_routes.parse_a1111_base_request_with_state(mut irh_a, a_sdxl) or { panic(err) }
	assert req_a.width == 1024 && req_a.height == 1024 && req_a.steps == 6
	assert req_a.cfg_scale == 2.0 && req_a.sampler == .dpmpp_2m && req_a.scheduler == .karras

	a_ov := infra.decode_json_object('{"model":"sdxl-lightning","prompt":"city","width":640,"height":480,"steps":12,"cfg_scale":5.0,"sampler_name":"Euler"}') or {
		panic(err)
	}
	mut irh_ao := image_routes.ImageRoutesHandler{}
	req_a_ov := image_routes.parse_a1111_base_request_with_state(mut irh_ao, a_ov) or { panic(err) }
	assert req_a_ov.width == 640 && req_a_ov.height == 480 && req_a_ov.steps == 12
	assert req_a_ov.cfg_scale == 5.0 && req_a_ov.sampler == .euler
}

struct ParsedJsPreset {
	arch      string
	is_fast   bool
	width     int
	height    int
	steps     int
	cfg       f64
	sampler   string
	scheduler string
}

fn parse_js_preset_return(line string, arch string, is_fast bool) !ParsedJsPreset {
	lbrace := line.index('{') or { return error('missing { in: ${line}') }
	rbrace := line.last_index('}') or { return error('missing } in: ${line}') }
	if rbrace <= lbrace {
		return error('invalid braces in: ${line}')
	}
	body := line[lbrace + 1..rbrace]
	mut width := 0
	mut height := 0
	mut steps := 0
	mut cfg := -1.0
	mut sampler := ''
	mut scheduler := ''
	for pair in body.split(',') {
		colon := pair.index(':') or { return error('missing : in pair: ${pair}') }
		k := pair[..colon].trim_space()
		v := pair[colon + 1..].trim_space().trim("'")
		match k {
			'width' { width = v.int() }
			'height' { height = v.int() }
			'steps' { steps = v.int() }
			'cfg' { cfg = v.f64() }
			'sampler' { sampler = v }
			'scheduler' { scheduler = v }
			else { return error('unexpected preset field ${k} in: ${line}') }
		}
	}
	if width <= 0 || height <= 0 || steps <= 0 || cfg < 0.0 || sampler.len == 0
		|| scheduler.len == 0 {
		return error('incomplete JS preset parsed from: ${line}')
	}
	return ParsedJsPreset{
		arch:      arch
		is_fast:   is_fast
		width:     width
		height:    height
		steps:     steps
		cfg:       cfg
		sampler:   sampler
		scheduler: scheduler
	}
}

fn test_client_server_preset_parity_from_admin_js() {
	admin_path := os.join_path(os.dir(os.dir(os.dir(@FILE))), 'web', 'admin', 'js', 'studio',
		'core', 'core.js')
	src := os.read_file(admin_path) or { panic('failed to read ${admin_path}: ${err}') }
	fn_start := src.index('function imgStudioRecommendedPreset(modelName, arch) {') or {
		panic('imgStudioRecommendedPreset not found in ${admin_path}')
	}
	fn_end_rel := src[fn_start..].index('\n}\n') or {
		panic('end of imgStudioRecommendedPreset not found in ${admin_path}')
	}
	fn_body := src[fn_start..fn_start + fn_end_rel]

	mut parsed := []ParsedJsPreset{}
	mut cur_arch := 'default'
	mut next_is_fast := false
	for raw_line in fn_body.split('\n') {
		line := raw_line.trim_space()
		if line.starts_with("if (archL === '") {
			rest := line["if (archL === '".len..]
			end_q := rest.index("'") or { panic('malformed arch branch: ${line}') }
			cur_arch = rest[..end_q]
			next_is_fast = false
		} else if line.starts_with('if (hasKw([') && cur_arch != 'default' {
			next_is_fast = true
		} else if line.starts_with('return {') {
			arch_tag := if cur_arch == 'sd35' && !next_is_fast && parsed.len == 11 {
				'default'
			} else {
				cur_arch
			}
			p := parse_js_preset_return(line, arch_tag, next_is_fast) or { panic(err) }
			parsed << p
			next_is_fast = false
		}
	}
	assert parsed.len == 12, 'expected 12 literal preset returns in core.js, got ${parsed.len}'

	mut seen := map[string]bool{}
	for p in parsed {
		model_name, arch := match '${p.arch}:${p.is_fast}' {
			'qwen_image_21:true' { 'qwen_image_21_turbo', 'qwen_image_21' }
			'qwen_image_21:false' { 'qwen_image_21_base', 'qwen_image_21' }
			'sd15:true' { 'sd15-hyper', 'sd15' }
			'sd15:false' { 'sd15-base', 'sd15' }
			'sdxl:true' { 'sdxl-lightning', 'sdxl' }
			'sdxl:false' { 'sdxl-base', 'sdxl' }
			'flux1:true' { 'flux1-schnell', 'flux1' }
			'flux1:false' { 'flux1-dev', 'flux1' }
			'flux3_klein:false' { 'flux3_klein', 'flux3_klein' }
			'sd35:true' { 'sd35-turbo', 'sd35' }
			'sd35:false' { 'sd35-large', 'sd35' }
			'default:false' { 'unrecognized-model', 'unknown' }
			else { panic('unexpected JS preset branch ${p.arch}:${p.is_fast}') }
		}
		key := '${p.arch}:${p.is_fast}'
		assert !seen[key], 'duplicate JS preset branch ${key}'
		seen[key] = true

		srv := image_routes.recommended_image_defaults(model_name, arch)
		assert srv.width == p.width, '${key}: width server=${srv.width} js=${p.width}'
		assert srv.height == p.height, '${key}: height server=${srv.height} js=${p.height}'
		assert srv.steps == p.steps, '${key}: steps server=${srv.steps} js=${p.steps}'
		assert math.abs(f64(srv.cfg_scale) - p.cfg) < 1e-6, '${key}: cfg server=${srv.cfg_scale} js=${p.cfg}'
		assert srv.sampler.str() == p.sampler, '${key}: sampler server=${srv.sampler.str()} js=${p.sampler}'
		assert srv.scheduler.str() == p.scheduler, '${key}: scheduler server=${srv.scheduler.str()} js=${p.scheduler}'
		if p.arch == 'qwen_image_21' {
			v1_name := if p.is_fast { 'qwen_image_v1_turbo' } else { 'qwen_image_v1_base' }
			v1 := image_routes.recommended_image_defaults(v1_name, 'qwen_image_v1')
			assert v1.width == p.width && v1.height == p.height && v1.steps == p.steps
			assert math.abs(f64(v1.cfg_scale) - p.cfg) < 1e-6
			assert v1.sampler.str() == p.sampler && v1.scheduler.str() == p.scheduler
		}
	}
	assert seen.len == 12
}

fn srv_write_st_hdr(path string, keys []string) {
	mut parts := []string{}
	mut off := u64(0)
	for k in keys {
		end := off + 16
		parts << '"${k}":{"dtype":"BF16","shape":[2,4],"data_offsets":[${off},${end}]}'
		off = end
	}
	hdr := '{${parts.join(',')}}'.bytes()
	hl := u64(hdr.len)
	mut out := []u8{len: 8 + hdr.len + int(off)}
	for i in 0 .. 8 {
		out[i] = u8((hl >> (i * 8)) & 0xff)
	}
	for i, b in hdr {
		out[8 + i] = b
	}
	os.write_file_array(path, out) or { panic(err) }
}

// Scope: Shared ControlNet JSON contract across catalog, generate, and preprocess routes.
// Targets: /v1/image/controlnets, /v1/image/assets, /v1/images/generations, /v1/image/preprocess.
// Invariants: arch field present, enabled=false skipped cleanly, per-unit image_b64 overrides top-level,
//             preprocess accepts low_threshold/high_threshold in [0,1] or [0,255] and rejects invalid bounds.
fn test_image_controlnet_arch_per_unit_contract_and_preprocess_thresholds() {
	root := os.join_path(os.temp_dir(), 'esv_cn_contract_${os.getpid()}')
	models_dir := os.join_path(root, 'models')
	cn_dir := os.join_path(root, 'controlnets')
	os.rmdir_all(root) or {}
	os.mkdir_all(os.join_path(models_dir, 'qwen_c')) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer { os.rmdir_all(root) or {} }
	srv_write_st_hdr(os.join_path(cn_dir, 'qwen_fun.safetensors'), [
		'control_img_in.weight',
		'control_blocks.0.after_proj.weight',
	])
	srv_write_st_hdr(os.join_path(cn_dir, 'sdxl_edge.safetensors'), ['label_emb.0.0.weight'])

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir:     models_dir
		controlnet_dir: cn_dir
		default_model:  'qwen_c'
	})
	eng.refresh_assets() or { panic(err) }
	eng.register_backend('qwen_c', engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        'qwen_c'
		generate_fn: fn (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = init_image
			_ = mask
			_ = strength
			_ = mask_feather
			assert plan.stages[0].controlnets.len == 1
			assert plan.stages[0].controlnets[0].model == 'qwen_fun'
			assert plan.stages[0].controlnets[0].control_mode == .control_priority
			assert plan.stages[0].controlnets[0].resize_mode == .fill
			assert control_maps.len == 1
			px := []u8{len: 64 * 64 * 3, init: u8(120)}
			return imaging.encode_image(px, 64, 64, 3, .png, 90, seed)
		}
	}) or { panic(err) }
	_, mut h := img_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	admin.configure_image_asset_dirs_on(mut h.image_st.image_state, models_dir, '', '', cn_dir)
	defer { image_routes.clear_image_engine(mut h.image_st) }
	r_cn := h.handle(img_get('/v1/image/controlnets'))
	assert r_cn.status_code == 200
	assert r_cn.body.contains('"name":"qwen_fun","arch":"qwen_image_21"')
	assert r_cn.body.contains('"name":"sdxl_edge","arch":"sdxl"')

	r_assets := h.handle(img_get('/v1/image/assets'))
	assert r_assets.status_code == 200
	assert r_assets.body.contains('"name":"qwen_fun","arch":"qwen_image_21"')
	assert r_assets.body.contains('"name":"sdxl_edge","arch":"sdxl"')

	_, png_a := img_make_fixture_png_b64()
	png_b := png_a
	// Per-unit schema with disabled unit (missing model/image skipped cleanly) + enabled unit.
	gen_body := '{"model":"qwen_c","prompt":"lineart","width":64,"height":64,"steps":2,"control_image_b64":"${png_a}","controlnets":[{"enabled":false,"weight":1.0},{"model":"qwen_fun","enabled":true,"preprocessor":"canny","weight":0.8,"guidance_start":0.1,"guidance_end":0.9,"control_mode":"controlnet","resize_mode":"fill","preprocessor_low":0.1,"preprocessor_high":0.3,"image_b64":"${png_b}"}]}'
	r_gen := h.handle(img_post('/v1/images/generations', gen_body))
	assert r_gen.status_code == 200, r_gen.body

	// Top-level control_image_b64 / control_images_b64 binding keeps per-unit precedence.
	m_top := infra.decode_json_object('{"control_image_b64":"${png_a}","control_images_b64":["","${png_b}"],"controlnets":[{"model":"qwen_fun"},{"model":"sdxl_edge","image_b64":"UNIT_OVERRIDE"}]}') or {
		panic(err)
	}
	parsed := image_routes.parse_json_controlnet_units_with_top_level(m_top['controlnets'] or { panic('missing') },
		m_top) or { panic(err) }
	assert parsed.len == 2
	assert parsed[0].image_b64 == png_a
	assert parsed[1].image_b64 == 'UNIT_OVERRIDE'

	// Preprocess thresholds: [0,1], [0,255], low=1/high=100, dual fields, omitted default, and invalid bounds.
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_a}","preprocessor":"canny","low_threshold":0.1,"high_threshold":0.4}')).status_code == 200
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_a}","preprocessor":"canny","low_threshold":50,"high_threshold":150}')).status_code == 200
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_a}","preprocessor":"canny","low_threshold":1,"high_threshold":100}')).status_code == 200
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_a}","preprocessor":"canny","low_threshold":51,"high_threshold":153,"low_thresh":0.2,"high_thresh":0.6}')).status_code == 200
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_a}","preprocessor":"canny"}')).status_code == 200
	assert h.handle(img_post('/v1/image/preprocess', '{"image_b64":"${png_a}","preprocessor":"canny","low_threshold":0.8,"high_threshold":0.2}')).status_code == 400
}
