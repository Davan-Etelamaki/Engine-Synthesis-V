// Scope: Unit tests for postprocess, loopback, tokenize, palette/patch_shuffle preprocess, and progress preview APIs.
// Targets: /v1/image/postprocess, /v1/image/loopback, /v1/image/tokenize, /v1/image/preprocess, /sdapi/v1/progress.
// Invariants: stateless zero disk I/O, strict 400/405 bounds, color-locked loopback sequencing, BREAK chunking.
// Roofline: host-side HTTP handler routing and codec round-trip validation.
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import math
import net.http
import kv.core as kv_core
import server.http as srv_http
import server.image_routes

fn ip_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn make_test_scene_png_b64(w int, h int) string {
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			b := (y * w + x) * 3
			in_box := x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4
			if in_box {
				px[b] = 210
				px[b + 1] = 40
				px[b + 2] = 60
			} else {
				px[b] = 245
				px[b + 1] = 245
				px[b + 2] = 245
			}
		}
	}
	raw := imaging.encode_png(px, w, h, 3) or { panic(err) }
	return base64.encode(raw)
}

fn test_preprocess_palette_patch_shuffle_and_postprocess_routes() {
	_, mut h := ip_new_handler()
	png_b64 := make_test_scene_png_b64(32, 32)

	// Palette & patch_shuffle work directly via /v1/image/preprocess and mutate pixels accurately.
	in_px := imaging.decode_png(base64.decode_strict(png_b64) or { panic(err) }) or { panic(err) }
	rp := h.handle(http.Request{
		method: .post
		url:    '/v1/image/preprocess'
		data:   '{"image_b64":"${png_b64}","preprocessor":"palette","k_colors":2}'
	})
	assert rp.status_code == 200
	rp_m := (json2.decode[json2.Any](rp.body) or { panic(err) }).as_map()
	assert (rp_m['preprocessor'] or { panic('missing') }).str() == 'palette'
	pal_px := imaging.decode_png(base64.decode_strict((rp_m['image_b64'] or { panic('missing') }).str()) or {
		panic(err)
	}) or { panic(err) }
	mut uniq := map[u32]bool{}
	for i := 0; i < pal_px.width * pal_px.height; i++ {
		key := (u32(pal_px.pixels[i * pal_px.channels]) << 16) | (u32(pal_px.pixels[i * pal_px.channels + 1]) << 8) | u32(pal_px.pixels[i * pal_px.channels + 2])
		uniq[key] = true
	}
	assert uniq.len <= 2, 'palette k_colors=2 must emit <=2 unique RGB colors, got ${uniq.len}'

	rs := h.handle(http.Request{
		method: .post
		url:    '/v1/image/preprocess'
		data:   '{"image_b64":"${png_b64}","preprocessor":"patch_shuffle","patch_px":8,"seed":7}'
	})
	assert rs.status_code == 200
	rs_m := (json2.decode[json2.Any](rs.body) or { panic(err) }).as_map()
	shuf_px := imaging.decode_png(base64.decode_strict((rs_m['image_b64'] or { panic('missing') }).str()) or {
		panic(err)
	}) or { panic(err) }
	assert shuf_px.pixels != in_px.pixels, 'patch_shuffle must permute pixel positions'
	mut in_hist := map[u32]int{}
	mut sh_hist := map[u32]int{}
	for i := 0; i < in_px.width * in_px.height; i++ {
		ik := (u32(in_px.pixels[i * 3]) << 16) | (u32(in_px.pixels[i * 3 + 1]) << 8) | u32(in_px.pixels[i * 3 + 2])
		sk := (u32(shuf_px.pixels[i * shuf_px.channels]) << 16) | (u32(shuf_px.pixels[i * shuf_px.channels + 1]) << 8) | u32(shuf_px.pixels[i * shuf_px.channels + 2])
		in_hist[ik] += 1
		sh_hist[sk] += 1
	}
	assert in_hist == sh_hist, 'patch_shuffle must preserve exact global RGB multiset'

	// Distinct color-match reference (darker blue-tinted) proves histogram matching is active (L7).
	mut ref_rgb := []u8{len: 32 * 32 * 3}
	for i := 0; i < 32 * 32; i++ {
		ref_rgb[i * 3] = 40
		ref_rgb[i * 3 + 1] = 80
		ref_rgb[i * 3 + 2] = 190
	}
	ref_b64 := base64.encode(imaging.encode_png(ref_rgb, 32, 32, 3) or { panic(err) })

	// Postprocess resize + unsharp + color match + cutout -> RGBA PNG.
	r_pp := h.handle(http.Request{
		method: .post
		url:    '/v1/image/postprocess'
		data:   '{"image_b64":"${png_b64}","scale":2.0,"resampler":"lanczos3","auto_levels":true,"gamma":1.1,"sharpen_amount":0.5,"sharpen_radius":1,"sharpen_threshold":2,"color_match_ref_b64":"${ref_b64}","color_match_mode":"histogram","color_match_strength":0.8,"cutout_bg":true,"cutout_tolerance":15,"cutout_feather":1,"output_format":"png","strip_metadata":true}'
	})
	assert r_pp.status_code == 200
	pp_m := (json2.decode[json2.Any](r_pp.body) or { panic(err) }).as_map()
	assert (pp_m['width'] or { panic('missing') }).int() == 64
	assert (pp_m['height'] or { panic('missing') }).int() == 64
	assert (pp_m['channels'] or { panic('missing') }).int() == 4
	out_px := imaging.decode_png(base64.decode_strict((pp_m['image_b64'] or { panic('missing') }).str()) or {
		panic(err)
	}) or { panic(err) }
	assert out_px.pixels[3] == 0
	assert out_px.pixels[(32 * 64 + 32) * 4 + 3] == 255

	// Invalid method / dims / resampler fail fast.
	assert h.handle(http.Request{ method: .get, url: '/v1/image/postprocess' }).status_code == 405
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/postprocess'
		data:   '{"image_b64":"${png_b64}","width":9000,"height":32}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/postprocess'
		data:   '{"image_b64":"${png_b64}","resampler":"nearest_bogus"}'
	}).status_code == 400
}

fn test_loopback_progress_preview_and_tokenize_routes() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	init_b64 := make_test_scene_png_b64(64, 64)
	init_raw := base64.decode_strict(init_b64) or { panic(err) }
	mut calls := 0
	mut last_strength := f32(0.0)
	mut seen_init_hashes := []u64{}
	mut c_ptr := &calls
	mut s_ptr := &last_strength
	mut h_ptr := &seen_init_hashes

	eng.register_backend('sdxl_test', engine.RegisteredBackend{
		arch:        .sdxl
		name:        'sdxl_test'
		generate_fn: fn [c_ptr, s_ptr, h_ptr] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = plan
			_ = mask
			_ = control_maps
			_ = mask_feather
			ii := init_image or { return error('loopback backend expected non-none init_image') }
			mut fnv := u64(14695981039346656037)
			for b in ii.pixels {
				fnv ^= u64(b)
				fnv *= u64(1099511628211)
			}
			unsafe {
				*c_ptr += 1
				*s_ptr = strength
				(*h_ptr) << fnv
			}
			// Slightly shift incoming init_image brighter so passes chain and color_lock proves active normalization.
			mut shifted := ii.pixels.clone()
			for i := 0; i < shifted.len; i++ {
				v := int(shifted[i]) + 20
				shifted[i] = u8(if v > 255 { 255 } else { v })
			}
			out_png := imaging.encode_png(shifted, ii.width, ii.height, ii.channels)!
			return core.EncodedImage{
				data:      out_png
				format:    .png
				width:     ii.width
				height:    ii.height
				channels:  ii.channels
				seed:      seed
				mime_type: 'image/png'
			}
		}
	}) or { panic(err) }
	_, mut h := ip_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut h.image_st)
	}

	// B8: Loopback runs exact iterations with decaying strength and color lock.
	init_px := imaging.decode_png(init_raw) or { panic(err) }
	mut init_mean_g := 0.0
	for i := 0; i < init_px.width * init_px.height; i++ {
		init_mean_g += f64(init_px.pixels[i * 3 + 1])
	}
	init_mean_g /= f64(init_px.width * init_px.height)

	r_lb := h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"castle","image_b64":"${init_b64}","iterations":3,"strength":0.6,"denoise_decay":0.8,"zoom_per_pass":1.05,"rotate_deg_per_pass":2.0,"color_lock":true,"seed":10,"width":64,"height":64,"steps":2}'
	})
	assert r_lb.status_code == 200
	assert calls == 3
	assert seen_init_hashes.len == 3
	assert seen_init_hashes[0] != seen_init_hashes[1], 'loopback pass 1 init_image must differ from pass 0'
	assert seen_init_hashes[1] != seen_init_hashes[2], 'loopback pass 2 init_image must differ from pass 1'
	assert seen_init_hashes[0] != seen_init_hashes[2], 'loopback pass 2 init_image must differ from pass 0'
	expected_last := f64(0.6) * math.pow(0.8, 2.0)
	assert math.abs(f64(last_strength) - expected_last) < 1e-3
	lb_m := (json2.decode[json2.Any](r_lb.body) or { panic(err) }).as_map()
	assert (lb_m['iterations_completed'] or { panic('missing') }).int() == 3
	lb_px := imaging.decode_png(base64.decode_strict((lb_m['image_b64'] or { panic('missing image_b64') }).str()) or {
		panic(err)
	}) or { panic(err) }
	mut lock_mean_g := 0.0
	for i := 0; i < lb_px.width * lb_px.height; i++ {
		lock_mean_g += f64(lb_px.pixels[i * lb_px.channels + 1])
	}
	lock_mean_g /= f64(lb_px.width * lb_px.height)

	// Negative control: color_lock:false lets brightness drift +20 above init_mean_g.
	r_lb_nolock := h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"castle","image_b64":"${init_b64}","iterations":3,"strength":0.6,"denoise_decay":0.8,"color_lock":false,"seed":10,"width":64,"height":64,"steps":2}'
	})
	assert r_lb_nolock.status_code == 200
	nl_m := (json2.decode[json2.Any](r_lb_nolock.body) or { panic(err) }).as_map()
	nl_px := imaging.decode_png(base64.decode_strict((nl_m['image_b64'] or { panic('missing image_b64') }).str()) or {
		panic(err)
	}) or { panic(err) }
	mut nolock_mean_g := 0.0
	for i := 0; i < nl_px.width * nl_px.height; i++ {
		nolock_mean_g += f64(nl_px.pixels[i * nl_px.channels + 1])
	}
	nolock_mean_g /= f64(nl_px.width * nl_px.height)
	assert math.abs(lock_mean_g - init_mean_g) < math.abs(nolock_mean_g - init_mean_g), 'color_lock must pull mean (${lock_mean_g}) closer to init (${init_mean_g}) than unlocked (${nolock_mean_g})'

	// Out-of-bounds / malformed loopback args fail with 400.
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"bad","image_b64":"${init_b64}","iterations":17}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"bad","image_b64":"${init_b64}","iterations":0}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"bad","image_b64":"${init_b64}","strength":-0.2}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"bad"}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{not valid json'
	}).status_code == 400

	// B9: /sdapi/v1/progress emits current_image when preview slot set, omits when cleared.
	image_routes.set_image_preview_b64(mut h.image_st, '')
	pr_empty := h.handle(http.Request{ method: .get, url: '/sdapi/v1/progress' })
	assert pr_empty.status_code == 200
	assert !pr_empty.body.contains('current_image')

	image_routes.set_image_preview_b64(mut h.image_st, init_b64)
	pr_full := h.handle(http.Request{ method: .get, url: '/sdapi/v1/progress' })
	assert pr_full.status_code == 200
	pr_m := (json2.decode[json2.Any](pr_full.body) or { panic(err) }).as_map()
	assert (pr_m['current_image'] or { panic('missing current_image') }).str() == init_b64
	image_routes.set_image_preview_b64(mut h.image_st, '')

	// B10: /v1/image/tokenize splits strictly on uppercase BREAK and picks chunk size by arch.
	r_clip := h.handle(http.Request{
		method: .post
		url:    '/v1/image/tokenize'
		data:   '{"prompt":"red fox break time BREAK blue lake","arch":"sdxl"}'
	})
	assert r_clip.status_code == 200
	cm := (json2.decode[json2.Any](r_clip.body) or { panic(err) }).as_map()
	assert (cm['chunk_size'] or { panic('missing') }).int() == 75
	assert (cm['chunk_count'] or { panic('missing') }).int() == 2
	assert (cm['tokenizer_mode'] or { panic('missing') }).str() == 'word_subword_approx'

	r_t5 := h.handle(http.Request{
		method: .post
		url:    '/v1/image/tokenize'
		data:   '{"prompt":"detailed mountain sunrise","arch":"qwen_image_21"}'
	})
	assert r_t5.status_code == 200
	tm := (json2.decode[json2.Any](r_t5.body) or { panic(err) }).as_map()
	assert (tm['chunk_size'] or { panic('missing') }).int() == 512
	assert (tm['total_tokens'] or { panic('missing') }).int() > 0
}

fn test_loopback_timeout_budget_and_per_pass_validation() {
	_, mut h := ip_new_handler()
	init_b64 := make_test_scene_png_b64(64, 64)
	orig_to := image_routes.get_image_gen_timeout_ms(mut h.image_st)
	defer {
		h.image_st.set_gen_timeout_ms(orig_to) or {}
	}
	// Explicit 30s timeout cannot satisfy 16 passes * 2000ms min budget -> HTTP 400.
	h.image_st.set_gen_timeout_ms(30_000) or { panic(err) }
	r_16 := h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"budget","image_b64":"${init_b64}","iterations":16}'
	})
	assert r_16.status_code == 400

	// Configured short timeout rejects even 2 passes upfront with HTTP 400.
	h.image_st.set_gen_timeout_ms(3000) or { panic(err) }
	r_short := h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"budget","image_b64":"${init_b64}","iterations":2}'
	})
	assert r_short.status_code == 400
	assert r_short.body.contains('timeout budget')

	// Sufficient budget proceeds past validation to engine check (503 when inactive).
	h.image_st.set_gen_timeout_ms(5000) or { panic(err) }
	r_inactive := h.handle(http.Request{
		method: .post
		url:    '/v1/image/loopback'
		data:   '{"model":"sdxl_test","prompt":"budget","image_b64":"${init_b64}","iterations":2}'
	})
	assert r_inactive.status_code == 503
}
