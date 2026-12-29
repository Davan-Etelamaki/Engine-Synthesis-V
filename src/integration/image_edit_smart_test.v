// Unit tests for smart model-recommended JSON, edit defaults, mask options, and threshold preprocess.
// Verifies "recommended" metadata on /v1/image/models and /v1/image/assets, sampler-scheduler
// coupling, masked vs unmasked edit strength defaults, full-res/fill/expand/invert/ControlNet
// parsing across JSON/multipart/img2img, and threshold preprocessing in [0,1] and [0,255].
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.gpu_pipeline
import diffusion.imaging
import encoding.base64
import json2
import math
import net.http
import os
import time
import kv.core as kv_core
import server.http as srv_http
import server.image_routes
import server.infra
import server.prompt_assist

fn es_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn test_smart_recommended_json_and_edit_contract() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	// Non-uniform gradient input so fill_blur / latent_noise / crop/paste prove active mutation.
	mut px := []u8{len: 64 * 64 * 3}
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			off := (y * 64 + x) * 3
			in_box := x >= 24 && x <= 39 && y >= 24 && y <= 39
			if in_box {
				px[off] = 240
				px[off + 1] = 220
				px[off + 2] = 200
			} else {
				px[off] = u8(20 + x)
				px[off + 1] = u8(40 + y)
				px[off + 2] = u8(60)
			}
		}
	}
	raw_png := imaging.encode_png(px, 64, 64, 3) or { panic(err) }
	png_b64 := base64.encode(raw_png)

	// Small rect mask [24..39, 24..39] for dilation/feather/invert/full-res proofs.
	mut mpx := []u8{len: 64 * 64 * 3, init: 0}
	for y := 24; y <= 39; y++ {
		for x := 24; x <= 39; x++ {
			off := (y * 64 + x) * 3
			mpx[off] = 255
			mpx[off + 1] = 255
			mpx[off + 2] = 255
		}
	}
	mask_png := imaging.encode_png(mpx, 64, 64, 3) or { panic(err) }
	mask_b64 := base64.encode(mask_png)

	mut last_strength := f32(-1.0)
	mut last_denoise := f32(-1.0)
	mut last_cn_count := 0
	mut last_pixel_perfect := false
	mut last_feather := -1
	mut last_init_px := []u8{}
	mut last_init_w := 0
	mut last_init_h := 0
	mut last_mask_px := []u8{}
	mut ls_ptr := &last_strength
	mut ld_ptr := &last_denoise
	mut lc_ptr := &last_cn_count
	mut lp_ptr := &last_pixel_perfect
	mut lf_ptr := &last_feather
	mut lip_ptr := &last_init_px
	mut liw_ptr := &last_init_w
	mut lih_ptr := &last_init_h
	mut lmp_ptr := &last_mask_px

	eng.register_backend('sd15_base', engine.RegisteredBackend{
		arch:        .sd15
		name:        'sd15_base'
		generate_fn: fn [raw_png, ls_ptr, ld_ptr, lc_ptr, lp_ptr, lf_ptr, lip_ptr, liw_ptr, lih_ptr, lmp_ptr] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			unsafe {
				*ls_ptr = strength
				*lf_ptr = mask_feather
				if ii := init_image {
					*lip_ptr = ii.pixels.clone()
					*liw_ptr = ii.width
					*lih_ptr = ii.height
				} else {
					*lip_ptr = []u8{}
					*liw_ptr = 0
					*lih_ptr = 0
				}
				if mk := mask {
					*lmp_ptr = mk.pixels.clone()
				} else {
					*lmp_ptr = []u8{}
				}
				if plan.stages.len > 0 {
					*ld_ptr = plan.stages[0].denoise
					*lc_ptr = control_maps.len
					*lp_ptr = plan.stages[0].controlnets.len > 0
						&& plan.stages[0].controlnets[0].pixel_perfect
				}
			}
			// Return distinct RGB matching init_image dimensions so crop/paste is verifiable.
			rw := if ii := init_image { ii.width } else { 64 }
			rh := if ii := init_image { ii.height } else { 64 }
			mut out_px := []u8{len: rw * rh * 3}
			for i := 0; i < rw * rh; i++ {
				out_px[i * 3] = 10
				out_px[i * 3 + 1] = 200
				out_px[i * 3 + 2] = 90
			}
			out_png := imaging.encode_png(out_px, rw, rh, 3) or { return err }
			return core.EncodedImage{
				data:      out_png
				format:    .png
				width:     rw
				height:    rh
				channels:  3
				seed:      seed
				mime_type: 'image/png'
			}
		}
	}) or { panic(err) }
	_, mut h := es_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut h.image_st)
	}

	// 1. Both /v1/image/models and /v1/image/assets emit the full "recommended" object.
	for ep in ['/v1/image/models', '/v1/image/assets'] {
		r := h.handle(http.Request{ method: .get, url: ep })
		assert r.status_code == 200
		root := (json2.decode[json2.Any](r.body) or { panic(err) }).as_map()
		models := (root['models'] or { panic('missing models on ${ep}') }).as_array()
		assert models.len == 1
		rec := (models[0].as_map()['recommended'] or { panic('missing recommended on ${ep}') }).as_map()
		assert (rec['native_base_px'] or { panic('missing') }).int() == 512
		assert (rec['max_recommended_px'] or { panic('missing') }).int() == 768
		assert (rec['stride_px'] or { panic('missing') }).int() == 64
		assert (rec['supports_clip_skip'] or { panic('missing') }).bool() == true
		assert (rec['is_distilled'] or { panic('missing') }).bool() == false
		vs := (rec['valid_schedulers'] or { panic('missing') }).as_array()
		assert vs.len == 2 && vs[0].str() == 'karras' && vs[1].str() == 'ddim'
	}

	// 2. Sampler <-> scheduler coupling when scheduler is omitted on sd15 (ddim valid).
	gen_m := (json2.decode[json2.Any]('{"model":"sd15_base","prompt":"cabin","sampler":"ddim","width":64,"height":64,"steps":2}') or {
		panic(err)
	}).as_map()
	mut irh_gen := image_routes.ImageRoutesHandler{}
	gen_req := image_routes.parse_openai_image_gen_request_with_state(mut irh_gen, gen_m, '') or { panic(err) }
	assert gen_req.scheduler == .ddim

	// 3. Edit strength default: 0.75 unmasked, 0.85 masked, and explicit strength honored.
	r_unmasked := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"warm","image_b64":"${png_b64}","width":64,"height":64,"steps":2}'
	})
	assert r_unmasked.status_code == 200
	assert math.abs(f64(last_strength) - 0.75) < 1e-4
	assert math.abs(f64(last_denoise) - 0.75) < 1e-4
	assert last_init_w == 64 && last_init_h == 64 && last_init_px.len == px.len

	// Explicit strength override (0.42) overrides default 0.75.
	r_override := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"warm","image_b64":"${png_b64}","strength":0.42,"width":64,"height":64,"steps":2}'
	})
	assert r_override.status_code == 200
	assert math.abs(f64(last_strength) - 0.42) < 1e-4

	// Capture original fill init_image & uninverted mask for differential assertions.
	r_orig := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"inpaint","image_b64":"${png_b64}","mask_b64":"${mask_b64}","mask_expand":0,"mask_feather":0,"invert_mask":false,"inpaint_fill":"original","width":64,"height":64,"steps":2}'
	})
	assert r_orig.status_code == 200
	orig_init := last_init_px.clone()
	orig_mask := last_mask_px.clone()
	assert orig_mask[(24 * 64 + 24) * 3] == 255
	assert orig_mask[(22 * 64 + 24) * 3] == 0

	// 128x128 gradient image and 16x16 mask [80..95, 80..95] centered in quadrant [64..127, 64..127].
	// After expand=2, feather=4 (3x r=2 blur -> 6px), and padding=8, the span is [64..111], so
	// align_crop_span (which snaps lo down to a 64px multiple) crops to 64x64 at (64,64) while
	// leaving pixel (0,0) outside the crop box. (A mask straddling x=64/y=64 would snap to 128x128.)
	mut px128 := []u8{len: 128 * 128 * 3}
	for y := 0; y < 128; y++ {
		for x := 0; x < 128; x++ {
			off := (y * 128 + x) * 3
			in_box := x >= 80 && x <= 95 && y >= 80 && y <= 95
			if in_box {
				px128[off] = 240
				px128[off + 1] = 220
				px128[off + 2] = 200
			} else {
				px128[off] = u8(20 + x)
				px128[off + 1] = u8(40 + y)
				px128[off + 2] = u8(60)
			}
		}
	}
	png128_b64 := base64.encode(imaging.encode_png(px128, 128, 128, 3) or { panic(err) })
	mut mpx128 := []u8{len: 128 * 128 * 3, init: 0}
	for y := 80; y <= 95; y++ {
		for x := 80; x <= 95; x++ {
			off := (y * 128 + x) * 3
			mpx128[off] = 255
			mpx128[off + 1] = 255
			mpx128[off + 2] = 255
		}
	}
	mask128_b64 := base64.encode(imaging.encode_png(mpx128, 128, 128, 3) or { panic(err) })
	// fill_blur + expand=2 + feather=4 mutates init_image & expands/feathers mask.
	r_masked := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"inpaint","image_b64":"${png128_b64}","mask_b64":"${mask128_b64}","mask_expand":2,"mask_feather":4,"invert_mask":false,"inpaint_fill":"fill_blur","inpaint_full_res":true,"inpaint_full_res_padding":8,"width":128,"height":128,"steps":2,"controlnets":[{"model":"sd15_canny","enabled":true,"preprocessor":"canny","weight":0.7,"pixel_perfect":true,"image_b64":"${png128_b64}"}]}'
	})
	assert r_masked.status_code == 200
	assert math.abs(f64(last_strength) - 0.85) < 1e-4
	assert math.abs(f64(last_denoise) - 0.85) < 1e-4
	assert last_cn_count == 1
	assert last_pixel_perfect
	// engine.edit_image pre-feathers work_mask once and forwards mask_feather=0 to prevent double-feathering.
	assert last_feather == 0
	assert last_init_w < 128 && last_init_h < 128 && last_init_w % 64 == 0 && last_init_h % 64 == 0, 'inpaint_full_res must crop below 128x128 with 64px UNet alignment'
	// Verify returned composited PNG preserves unmasked top-left pixel bit-exact.
	rm_json := (json2.decode[json2.Any](r_masked.body) or { panic(err) }).as_map()
	rm_data := (rm_json['data'] or { panic('missing data') }).as_array()
	rm_b64 := (rm_data[0].as_map()['b64_json'] or { panic('missing b64_json') }).str()
	rm_px := imaging.decode_png(base64.decode_strict(rm_b64) or { panic(err) }) or { panic(err) }
	assert rm_px.width == 128 && rm_px.height == 128
	assert rm_px.pixels[0] == px128[0] && rm_px.pixels[1] == px128[1] && rm_px.pixels[2] == px128[2]

	// Full-frame fill_blur mutates masked center relative to original fill.
	r_blur := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"inpaint","image_b64":"${png_b64}","mask_b64":"${mask_b64}","mask_expand":2,"mask_feather":4,"invert_mask":false,"inpaint_fill":"fill_blur","width":64,"height":64,"steps":2}'
	})
	assert r_blur.status_code == 200
	assert last_init_px != orig_init, 'fill_blur must mutate init_image pixels'
	assert last_mask_px[(22 * 64 + 30) * 3] > 0, 'mask_expand=2 must expand onto y=22'
	mut saw_feathered := false
	for i := 0; i < 64 * 64; i++ {
		v := last_mask_px[i * 3]
		if v > 0 && v < 255 {
			saw_feathered = true
			break
		}
	}
	assert saw_feathered, 'mask_feather=4 must yield intermediate values strictly in (0, 255)'

	// invert_mask:true flips mask pixels so sum == 255 everywhere.
	r_inv := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"inpaint","image_b64":"${png_b64}","mask_b64":"${mask_b64}","mask_expand":0,"mask_feather":0,"invert_mask":true,"inpaint_fill":"original","width":64,"height":64,"steps":2}'
	})
	assert r_inv.status_code == 200
	for i := 0; i < 64 * 64; i++ {
		assert int(orig_mask[i * 3]) + int(last_mask_px[i * 3]) == 255
	}

	// latent_noise leaves pixel-space init_image untouched so noise is injected in latent space
	// inside the denoising stage without corrupting VAE boundary receptive fields.
	r_noise := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"inpaint","image_b64":"${png_b64}","mask_b64":"${mask_b64}","inpaint_fill":"latent_noise","width":64,"height":64,"steps":2}'
	})
	assert r_noise.status_code == 200
	assert last_init_px == orig_init, 'latent_noise must leave pixel-space init_image untouched'

	// Explicit invalid inpaint_fill & out-of-range strength fail closed with 400.
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"bad","image_b64":"${png_b64}","inpaint_fill":"bogus","width":64,"height":64,"steps":2}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"bad","image_b64":"${png_b64}","strength":1.5,"width":64,"height":64,"steps":2}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_base","prompt":"bad","image_b64":"${png_b64}","strength":-0.1,"width":64,"height":64,"steps":2}'
	}).status_code == 400

	// 4. Preprocess threshold accepts [0,1] and [0,255] and rejects out-of-range.
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/preprocess'
		data:   '{"image_b64":"${png_b64}","preprocessor":"threshold","threshold":0.5}'
	}).status_code == 200
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/preprocess'
		data:   '{"image_b64":"${png_b64}","preprocessor":"threshold","threshold":180}'
	}).status_code == 200
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/image/preprocess'
		data:   '{"image_b64":"${png_b64}","preprocessor":"threshold","threshold":300}'
	}).status_code == 400
}

fn test_recommended_metadata_all_8_arches() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	arches := [
		core.DiffusionArch.sd15,
		core.DiffusionArch.sdxl,
		core.DiffusionArch.sd35,
		core.DiffusionArch.flux1,
		core.DiffusionArch.flux2,
		core.DiffusionArch.flux3_klein,
		core.DiffusionArch.qwen_image_v1,
		core.DiffusionArch.qwen_image_21,
	]
	for i, arch in arches {
		name := 'fam_${i}'
		eng.register_backend(name, engine.RegisteredBackend{
			arch:        arch
			name:        name
			generate_fn: fn (_plan core.WorkflowPlan, _seed i64, _ii ?core.DecodedPixels, _m ?core.DecodedPixels, _c []core.EncodedImage, _s f32, _f int) !core.EncodedImage {
				return error('unused')
			}
		}) or { panic(err) }
	}
	_, mut h := es_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer { image_routes.clear_image_engine(mut h.image_st) }
	r := h.handle(http.Request{ method: .get, url: '/v1/image/models' })
	assert r.status_code == 200
	root := (json2.decode[json2.Any](r.body) or { panic(err) }).as_map()
	models := (root['models'] or { panic('missing models') }).as_array()
	assert models.len == 8
	for entry in models {
		rec := (entry.as_map()['recommended'] or { panic('missing recommended') }).as_map()
		assert (rec['native_base_px'] or { panic('missing') }).int() >= 512
		assert (rec['stride_px'] or { panic('missing') }).int() >= 8
		vs := (rec['valid_schedulers'] or { panic('missing') }).as_array()
		assert vs.len >= 1
	}
}

fn es_write_min_sd15_controlnet(path string) {
	hdr := '{"down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]}}'
	hdr_bytes := hdr.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut out := []u8{len: 8 + hdr_bytes.len + 32}
	for i in 0 .. 8 {
		out[i] = u8((hdr_len >> (i * 8)) & u64(0xff))
	}
	for i, b in hdr_bytes {
		out[8 + i] = b
	}
	os.write_file_array(path, out) or { panic(err) }
}

fn test_prompt_assist_routes_wired_never_unknown_endpoint() {
	_, mut h := es_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}

	r_status_get := h.handle(http.Request{
		method: .get
		url:    '/v1/image/prompt-assist/status'
	})
	assert r_status_get.status_code == 200
	assert !r_status_get.body.contains('Unknown endpoint')
	assert r_status_get.body.contains('"configured":false')
	assert r_status_get.body.contains('"supports_vision":true')

	r_status_post := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist/status'
	})
	assert r_status_post.status_code == 405
	assert !r_status_post.body.contains('Unknown endpoint')

	r_assist_get := h.handle(http.Request{
		method: .get
		url:    '/v1/image/prompt-assist'
	})
	assert r_assist_get.status_code == 405
	assert !r_assist_get.body.contains('Unknown endpoint')

	r_assist_post := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"enhance","prompt":"warm sunlit studio"}'
	})
	assert r_assist_post.status_code == 503
	assert !r_assist_post.body.contains('Unknown endpoint')
	assert r_assist_post.body.contains('prompt_assist_unconfigured')
}

fn test_image_edits_rgba_40x56_and_controlnet_arch_mismatch() {
	tmp := os.join_path(os.temp_dir(), 'es_edit_cn_arch_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	es_write_min_sd15_controlnet(os.join_path(tmp, 'sd15_canny.safetensors'))

	// Real 40x56 non-square 4-channel RGBA PNG (IHDR color_type=6).
	w := 40
	h_px := 56
	mut rgba := []u8{len: w * h_px * 4}
	for y := 0; y < h_px; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			rgba[off] = u8((x * 6) % 256)
			rgba[off + 1] = u8((y * 4) % 256)
			rgba[off + 2] = u8(((x + y) * 3) % 256)
			rgba[off + 3] = u8(if x < 12 { 128 } else { 255 })
		}
	}
	raw_rgba_png := imaging.encode_png(rgba, w, h_px, 4) or { panic(err) }
	assert raw_rgba_png.len > 26 && raw_rgba_png[25] == 6, 'expected PNG IHDR color_type=6 (RGBA)'
	dec_rgba := imaging.decode_png(raw_rgba_png) or { panic(err) }
	assert dec_rgba.width == w && dec_rgba.height == h_px && dec_rgba.channels == 4
	rgba_b64 := base64.encode(raw_rgba_png)

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		controlnet_dir: tmp
	})
	mut eng_ptr := &eng
	mut got_w := 0
	mut got_h := 0
	mut got_ch := 0
	mut got_cn_count := 0
	mut gw_ptr := &got_w
	mut gh_ptr := &got_h
	mut gc_ptr := &got_ch
	mut gcn_ptr := &got_cn_count

	eng.register_backend('qwen21_base', engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        'qwen21_base'
		generate_fn: fn [eng_ptr, gw_ptr, gh_ptr, gc_ptr, gcn_ptr] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, _mask ?core.DecodedPixels, control_maps []core.EncodedImage, _strength f32, _mask_feather int) !core.EncodedImage {
			mut rt := gpu_pipeline.GpuQwenImageRuntime{
				arch: .qwen_image_21
			}
			unsafe {
				_ = engine.resolve_live_qwen_controlnet(mut *eng_ptr, mut rt, &plan)!
				if ii := init_image {
					*gw_ptr = ii.width
					*gh_ptr = ii.height
					*gc_ptr = ii.channels
				} else {
					*gw_ptr = 0
					*gh_ptr = 0
					*gc_ptr = 0
				}
				*gcn_ptr = control_maps.len
			}
			rw := if ii := init_image { ii.width } else { 40 }
			rh := if ii := init_image { ii.height } else { 56 }
			out_px := []u8{len: rw * rh * 3, init: 120}
			out_png := imaging.encode_png(out_px, rw, rh, 3)!
			return core.EncodedImage{
				data:      out_png
				format:    .png
				width:     rw
				height:    rh
				channels:  3
				seed:      seed
				mime_type: 'image/png'
			}
		}
	}) or { panic(err) }

	// Separate backend without real ControlNet file lookup to verify RGBA + controlnets acceptance.
	eng.register_backend('sd15_rgba_ok', engine.RegisteredBackend{
		arch:        .sd15
		name:        'sd15_rgba_ok'
		generate_fn: fn [gw_ptr, gh_ptr, gc_ptr, gcn_ptr] (_plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, _mask ?core.DecodedPixels, control_maps []core.EncodedImage, _strength f32, _mask_feather int) !core.EncodedImage {
			unsafe {
				if ii := init_image {
					*gw_ptr = ii.width
					*gh_ptr = ii.height
					*gc_ptr = ii.channels
				} else {
					*gw_ptr = 0
					*gh_ptr = 0
					*gc_ptr = 0
				}
				*gcn_ptr = control_maps.len
			}
			rw := if ii := init_image { ii.width } else { 40 }
			rh := if ii := init_image { ii.height } else { 56 }
			out_px := []u8{len: rw * rh * 3, init: 90}
			out_png := imaging.encode_png(out_px, rw, rh, 3)!
			return core.EncodedImage{
				data:      out_png
				format:    .png
				width:     rw
				height:    rh
				channels:  3
				seed:      seed
				mime_type: 'image/png'
			}
		}
	}) or { panic(err) }

	// Separate RGBA-capable backend without ControlNet file lookup to verify transparent c=4 preservation.
	eng.register_backend('qwen21_rgba_ok', engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        'qwen21_rgba_ok'
		generate_fn: fn [gw_ptr, gh_ptr, gc_ptr, gcn_ptr] (_plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, _mask ?core.DecodedPixels, control_maps []core.EncodedImage, _strength f32, _mask_feather int) !core.EncodedImage {
			unsafe {
				if ii := init_image {
					*gw_ptr = ii.width
					*gh_ptr = ii.height
					*gc_ptr = ii.channels
				} else {
					*gw_ptr = 0
					*gh_ptr = 0
					*gc_ptr = 0
				}
				*gcn_ptr = control_maps.len
			}
			rw := if ii := init_image { ii.width } else { 40 }
			rh := if ii := init_image { ii.height } else { 56 }
			out_px := []u8{len: rw * rh * 4, init: 180}
			out_png := imaging.encode_png(out_px, rw, rh, 4)!
			return core.EncodedImage{
				data:      out_png
				format:    .png
				width:     rw
				height:    rh
				channels:  4
				seed:      seed
				mime_type: 'image/png'
			}
		}
	}) or { panic(err) }

	_, mut h := es_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut h.image_st)
	}

	// 1. Real 40x56 RGBA (color_type=6) image_b64 + active controlnets unit succeeds (opaque default normalizes c=4->3, sd15 snaps dims to 64px stride).
	r_rgba_cn := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"sd15_rgba_ok","prompt":"clean studio","image_b64":"${rgba_b64}","width":${w},"height":${h_px},"steps":2,"controlnets":[{"model":"sd15_canny","enabled":true,"preprocessor":"canny","weight":0.8,"image_b64":"${rgba_b64}"}]}'
	})
	assert r_rgba_cn.status_code == 200, 'expected 200 for RGBA 40x56 + controlnets, got ${r_rgba_cn.status_code}: ${r_rgba_cn.body}'
	assert got_w == 64 && got_h == 64 && got_ch == 3
	assert got_cn_count == 1
	r_json := (json2.decode[json2.Any](r_rgba_cn.body) or { panic(err) }).as_map()
	r_data := (r_json['data'] or { panic('missing data') }).as_array()
	r_b64 := (r_data[0].as_map()['b64_json'] or { panic('missing b64_json') }).str()
	r_dec := imaging.decode_png(base64.decode_strict(r_b64) or { panic(err) }) or { panic(err) }
	assert r_dec.width == 64 && r_dec.height == 64

	// 2. Transparent background on RGBA-capable qwen_image_21 preserves c=4 RGBA channels and honors explicit 48x64 target dims.
	r_rgba_keep := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"qwen21_rgba_ok","prompt":"transparent cutout","background":"transparent","image_b64":"${rgba_b64}","width":48,"height":64,"steps":2,"controlnets":[{"model":"sd15_canny","enabled":true,"preprocessor":"canny","weight":0.8,"image_b64":"${rgba_b64}"}]}'
	})
	assert r_rgba_keep.status_code == 200, 'expected 200 for transparent RGBA 40x56 + controlnets, got ${r_rgba_keep.status_code}: ${r_rgba_keep.body}'
	assert got_w == 48 && got_h == 64 && got_ch == 4
	assert got_cn_count == 1

	// 3. Mismatched ControlNet arch (sd15_canny on qwen_image_21) fails closed with HTTP 400 and "arch mismatch".
	r_mismatch := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"qwen21_base","prompt":"edit","image_b64":"${rgba_b64}","width":48,"height":64,"steps":2,"controlnets":[{"model":"sd15_canny","enabled":true,"preprocessor":"canny","weight":1.0,"image_b64":"${rgba_b64}"}]}'
	})
	assert r_mismatch.status_code == 400, 'expected 400 for arch mismatch, got ${r_mismatch.status_code}: ${r_mismatch.body}'
	assert r_mismatch.body.contains('arch mismatch'), 'expected arch mismatch message, got: ${r_mismatch.body}'
	assert r_mismatch.body.contains('image_edit_failed')

	// Positive control: disabling the mismatched unit skips it and succeeds with HTTP 200.
	r_disabled := h.handle(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"qwen21_base","prompt":"edit","image_b64":"${rgba_b64}","width":48,"height":64,"steps":2,"controlnets":[{"model":"sd15_canny","enabled":false,"preprocessor":"canny","weight":1.0,"image_b64":"${rgba_b64}"}]}'
	})
	assert r_disabled.status_code == 200, 'expected 200 when mismatched controlnet disabled, got ${r_disabled.status_code}: ${r_disabled.body}'
	assert got_cn_count == 0
}

fn es_make_varied_rgb(w int, h int, seed u32) []u8 {
	mut out := []u8{len: w * h * 3}
	mut s := seed * u32(0x9e3779b1) + u32(0x85ebca6b)
	for i := 0; i < w * h; i++ {
		s ^= s << 13
		s ^= s >> 17
		s ^= s << 5
		idx := i * 3
		out[idx] = u8(s & 0xff)
		out[idx + 1] = u8((s >> 8) & 0xff)
		out[idx + 2] = u8((s >> 16) & 0xff)
	}
	return out
}

fn test_image_edit_512_to_1024_all_routes() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
		models_dir: '/tmp/nonexistent_routes_1024'
	})
	eng.register_backend('sd15_sz', engine.RegisteredBackend{
		arch:        .sd15
		name:        'sd15_sz'
		generate_fn: fn (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = init_image
			_ = mask
			_ = control_maps
			_ = strength
			_ = mask_feather
			st := plan.stages[0]
			px := es_make_varied_rgb(st.width, st.height, u32(st.width + st.height))
			return imaging.encode_image(px, st.width, st.height, 3, plan.output_format, 90, seed)
		}
	}) or { panic(err) }
	_, mut h := es_new_handler()
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut h.image_st)
	}
	init_png := imaging.encode_png(es_make_varied_rgb(512, 512, 7), 512, 512, 3) or {
		panic(err)
	}
	mut mpx := []u8{len: 512 * 512 * 3, init: 0}
	for y := 220; y < 292; y++ {
		for x := 220; x < 292; x++ {
			o := (y * 512 + x) * 3
			mpx[o] = 255
			mpx[o + 1] = 255
			mpx[o + 2] = 255
		}
	}
	mask_png := imaging.encode_png(mpx, 512, 512, 3) or { panic(err) }
	i_b64 := base64.encode(init_png)
	m_b64 := base64.encode(mask_png)
	for fr in ['false', 'true'] {
		r1 := h.handle(http.Request{
			method: .post
			url:    '/v1/images/edits'
			data:   '{"model":"sd15_sz","prompt":"hi","image_b64":"${i_b64}","mask_b64":"${m_b64}","width":1024,"height":1024,"steps":2,"inpaint_full_res":${fr}}'
		})
		assert r1.status_code == 200 && r1.body.contains('"width":1024,"height":1024')
		r2 := h.handle(http.Request{
			method: .post
			url:    '/sdapi/v1/img2img'
			data:   '{"model":"sd15_sz","prompt":"hi","init_images":["${i_b64}"],"mask":"${m_b64}","width":1024,"height":1024,"steps":2,"inpaint_full_res":${fr}}'
		})
		assert r2.status_code == 200
		img_b64 := (json2.decode[json2.Any](r2.body) or { panic(err) }).as_map()['images'] or {
			panic('missing images')
		}.as_array()[0].str()
		dec := imaging.decode_png(base64.decode(img_b64)) or { panic(err) }
		assert dec.width == 1024 && dec.height == 1024
	}
	m_null := infra.decode_json_object('{"model":"sd15-base","prompt":"x","width":null,"height":null}') or {
		panic(err)
	}
	mut irh_null := image_routes.ImageRoutesHandler{}
	req_null := image_routes.parse_openai_image_gen_request_with_state(mut irh_null, m_null, '') or { panic(err) }
	assert req_null.width == 512 && req_null.height == 512
}
