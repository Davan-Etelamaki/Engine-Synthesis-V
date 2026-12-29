module image_routes
import server.infra
import server.wire

import diffusion.core
import diffusion.engine
import diffusion.imaging
import diffusion.preproc
import encoding.base64
import json2
import math
import net.http
import time

const max_postproc_api_dim = imaging.max_postproc_api_dim
const max_postproc_api_pixels = imaging.max_postproc_api_pixels
const min_loopback_ms_per_pass = i64(2000)

pub fn decode_bounded_image_b64(raw_b64 string, label string) !core.DecodedPixels {
	return imaging.decode_bounded_image_b64(raw_b64, label)
}

fn (mut irh ImageRoutesHandler) handle_image_preprocess_extra(pre_kind string, img_b64 string, m map[string]json2.Any) http.Response {
	px := decode_bounded_image_b64(img_b64, 'preprocess') or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_image')
	}
	out_px := match pre_kind {
		'palette' {
			k := if 'k_colors' in m {
				parse_opt_int(m, 'k_colors', 16) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'invalid_k_colors')
				}
			} else {
				parse_opt_int(m, 'colors', 16) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'invalid_k_colors')
				}
			}
			preproc.preprocess_palette_grid(&px, k) or {
				return infra.image_err_resp(.bad_request, err.msg(), 'preprocess_failed')
			}
		}
		'patch_shuffle' {
			patch_px := if 'patch_px' in m {
				parse_opt_int(m, 'patch_px', 16) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'invalid_patch_px')
				}
			} else {
				parse_opt_int(m, 'patch_size', 16) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'invalid_patch_px')
				}
			}
			seed := if v := m['seed'] {
				if v is json2.Null { u64(0) } else { u64(v.i64()) }
			} else {
				u64(0)
			}
			preproc.preprocess_patch_shuffle(&px, patch_px, seed) or {
				return infra.image_err_resp(.bad_request, err.msg(), 'preprocess_failed')
			}
		}
		else {
			return infra.image_err_resp(.bad_request, 'unknown preprocessor kind: ${pre_kind}', 'invalid_preprocessor')
		}
	}
	png := imaging.encode_png(out_px.pixels, out_px.width, out_px.height, out_px.channels) or {
		return infra.image_err_resp(.internal_server_error, err.msg(), 'encode_failed')
	}
	return infra.image_json_resp(.ok, '{"image_b64":${wire.jstr(base64.encode(png))},"mime_type":"image/png","width":${out_px.width},"height":${out_px.height},"preprocessor":${wire.jstr(pre_kind)},"stateless":true}')
}

fn (mut irh ImageRoutesHandler) handle_image_postprocess(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/postprocess', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	img_b64 := if v := m['image_b64'] {
		if v is json2.Null { '' } else { v.str() }
	} else if v := m['image'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	mut cur := decode_bounded_image_b64(img_b64, 'postprocess') or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_image')
	}
	resampler := (if v := m['resampler'] {
		if v is json2.Null { 'lanczos3' } else { v.str() }
	} else {
		'lanczos3'
	}).trim_space().to_lower()
	if resampler !in ['lanczos3', 'bicubic', 'bilinear'] {
		return infra.image_err_resp(.bad_request, 'unsupported resampler: ${resampler} (expected lanczos3, bicubic, or bilinear)', 'invalid_resampler')
	}
	has_scale := 'scale' in m && m['scale'] or { json2.Any(json2.Null{}) } !is json2.Null
	has_w := 'width' in m && m['width'] or { json2.Any(json2.Null{}) } !is json2.Null
	has_h := 'height' in m && m['height'] or { json2.Any(json2.Null{}) } !is json2.Null
	mut dst_w := cur.width
	mut dst_h := cur.height
	if has_w || has_h {
		dst_w = parse_opt_int(m, 'width', cur.width) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_dimensions')
		}
		dst_h = parse_opt_int(m, 'height', cur.height) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_dimensions')
		}
	} else if has_scale {
		scale := parse_opt_f32(m, 'scale', f32(1.0)) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_scale')
		}
		if math.is_nan(f64(scale)) || math.is_inf(f64(scale), 0) || scale <= 0.0 || scale > 8.0 {
			return infra.image_err_resp(.bad_request, 'scale=${scale} must be finite in (0.0, 8.0]', 'invalid_scale')
		}
		dst_w = int(math.round(f64(cur.width) * f64(scale)))
		dst_h = int(math.round(f64(cur.height) * f64(scale)))
	}
	if dst_w <= 0 || dst_h <= 0 || dst_w > max_postproc_api_dim || dst_h > max_postproc_api_dim
		|| i64(dst_w) * i64(dst_h) > max_postproc_api_pixels {
		return infra.image_err_resp(.bad_request, 'target dimensions ${dst_w}x${dst_h} out of bounds [1, ${max_postproc_api_dim}]', 'invalid_dimensions')
	}
	if dst_w != cur.width || dst_h != cur.height {
		cur = match resampler {
			'lanczos3' {
				imaging.resize_lanczos3(&cur, dst_w, dst_h) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'resize_failed')
				}
			}
			'bicubic' {
				imaging.resize_bicubic(&cur, dst_w, dst_h) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'resize_failed')
				}
			}
			else {
				imaging.resize_pixels_with_mode(&cur, dst_w, dst_h, .just_resize)
			}
		}
	}
	auto_levels := parse_opt_bool(m, 'auto_levels', false) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	if auto_levels {
		cur = imaging.apply_auto_levels(&cur) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'auto_levels_failed')
		}
	}
	gamma := parse_opt_f32(m, 'gamma', f32(1.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_gamma')
	}
	if math.abs(f64(gamma) - 1.0) >= 1e-6 {
		cur = imaging.apply_gamma(&cur, gamma) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_gamma')
		}
	}
	sharpen_amount := parse_opt_f32(m, 'sharpen_amount', f32(0.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_sharpen')
	}
	sharpen_radius := parse_opt_int(m, 'sharpen_radius', 1) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_sharpen')
	}
	sharpen_threshold := parse_opt_int(m, 'sharpen_threshold', 0) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_sharpen')
	}
	if sharpen_amount != 0.0 {
		cur = imaging.apply_unsharp_mask(&cur, sharpen_amount, sharpen_radius, sharpen_threshold) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_sharpen')
		}
	}
	ref_b64 := if v := m['color_match_ref_b64'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	if ref_b64.trim_space().len > 0 {
		cm_mode := (if v := m['color_match_mode'] {
			if v is json2.Null { 'stats' } else { v.str() }
		} else {
			'stats'
		}).trim_space().to_lower()
		cm_strength := parse_opt_f32(m, 'color_match_strength', f32(1.0)) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_color_match')
		}
		ref_px := decode_bounded_image_b64(ref_b64, 'color_match_ref') or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_color_match_ref')
		}
		cur = match cm_mode {
			'histogram' {
				imaging.match_color_histogram(&cur, &ref_px, cm_strength) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'color_match_failed')
				}
			}
			'stats' {
				imaging.match_color_stats(&cur, &ref_px, cm_strength) or {
					return infra.image_err_resp(.bad_request, err.msg(), 'color_match_failed')
				}
			}
			else {
				return infra.image_err_resp(.bad_request, 'unsupported color_match_mode: ${cm_mode} (expected histogram or stats)', 'invalid_color_match')
			}
		}
	}
	tu_cfg := parse_tiled_upscale_cfg(m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_tiled_upscale')
	}
	if tu_cfg.enabled {
		target_w := i64(f64(cur.width) * f64(tu_cfg.scale))
		target_h := i64(f64(cur.height) * f64(tu_cfg.scale))
		if target_w <= 0 || target_h <= 0 || target_w > 16384 || target_h > 16384 {
			return infra.image_err_resp(.bad_request, 'tiled_upscale output dimensions ${target_w}x${target_h} out of bounds', 'tiled_upscale_bounds')
		}
		if target_w * target_h > max_postproc_api_pixels {
			return infra.image_err_resp(.bad_request, 'tiled_upscale output pixels (${target_w * target_h}) exceed API limit (${max_postproc_api_pixels})', 'tiled_upscale_bounds')
		}
		stride := tu_cfg.tile_size - tu_cfg.overlap
		if stride < tu_cfg.tile_size / 4 || stride <= 0 {
			return infra.image_err_resp(.bad_request, 'tiled_upscale stride (${stride}) too small for tile_size ${tu_cfg.tile_size}', 'tiled_upscale_bounds')
		}
		tx := (target_w + stride - 1) / stride
		ty := (target_h + stride - 1) / stride
		if tx * ty > max_tiled_upscale_tile_count {
			return infra.image_err_resp(.bad_request, 'tiled_upscale grid ${tx}x${ty}=${tx * ty} exceeds cap (${max_tiled_upscale_tile_count})', 'tiled_upscale_bounds')
		}
		tile_cb := fn [resampler] (tile_px core.DecodedPixels) !core.DecodedPixels {
			return if resampler == 'bicubic' {
				imaging.resize_bicubic(&tile_px, tile_px.width, tile_px.height)
			} else {
				imaging.resize_lanczos3(&tile_px, tile_px.width, tile_px.height)
			}
		}
		cur = engine.run_tiled_upscale_pixels(&cur, tu_cfg, tile_cb) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'tiled_upscale_failed')
		}
	}
	cutout_bg := parse_opt_bool(m, 'cutout_bg', false) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_cutout')
	}
	if cutout_bg {
		tol := parse_opt_int(m, 'cutout_tolerance', 24) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_cutout')
		}
		feather := parse_opt_int(m, 'cutout_feather', 2) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_cutout')
		}
		cur = imaging.extract_foreground_alpha(&cur, tol, feather) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'cutout_failed')
		}
	}
	fmt_str := if v := m['output_format'] {
		if v is json2.Null { 'png' } else { v.str() }
	} else {
		'png'
	}
	out_fmt := core.parse_output_format(fmt_str) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_output_format')
	}
	strip_meta := parse_opt_bool(m, 'strip_metadata', true) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	// Built-in PNG/JPEG/WebP encoders emit zero EXIF/tEXt metadata chunks.
	enc := imaging.encode_image(cur.pixels, cur.width, cur.height, cur.channels, out_fmt, 90, 0) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'encode_failed')
	}
	return infra.image_json_resp(.ok, '{"image_b64":${wire.jstr(base64.encode(enc.data))},"mime_type":${wire.jstr(enc.mime_type)},"width":${enc.width},"height":${enc.height},"channels":${enc.channels},"resampler":${wire.jstr(resampler)},"metadata_stripped":${strip_meta},"stateless":true}')
}

fn (mut irh ImageRoutesHandler) handle_image_loopback(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/loopback', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	base := parse_openai_image_gen_request_with_state(mut irh, m, '') or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_image_request')
	}
	img_b64 := if v := m['image_b64'] {
		if v is json2.Null { '' } else { v.str() }
	} else if v := m['image'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	init_px := decode_bounded_image_b64(img_b64, 'loopback') or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_image')
	}
	iterations := parse_opt_int(m, 'iterations', 3) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_loopback_options')
	}
	if iterations < 1 || iterations > 16 {
		return infra.image_err_resp(.bad_request, 'iterations=${iterations} out of bounds [1, 16]', 'invalid_loopback_options')
	}
	strength := parse_opt_f32(m, 'strength', f32(0.5)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_loopback_options')
	}
	if math.is_nan(f64(strength)) || math.is_inf(f64(strength), 0) || strength <= 0.0
		|| strength > 1.0 {
		return infra.image_err_resp(.bad_request, 'strength=${strength} must be finite in (0.0, 1.0]', 'invalid_loopback_options')
	}
	denoise_decay := parse_opt_f32(m, 'denoise_decay', f32(0.95)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_loopback_options')
	}
	if math.is_nan(f64(denoise_decay)) || math.is_inf(f64(denoise_decay), 0)
		|| denoise_decay < 0.5 || denoise_decay > 1.0 {
		return infra.image_err_resp(.bad_request, 'denoise_decay=${denoise_decay} must be finite in [0.5, 1.0]', 'invalid_loopback_options')
	}
	zoom := parse_opt_f32(m, 'zoom_per_pass', f32(1.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_loopback_options')
	}
	if math.is_nan(f64(zoom)) || math.is_inf(f64(zoom), 0) || zoom < 0.9 || zoom > 1.25 {
		return infra.image_err_resp(.bad_request, 'zoom_per_pass=${zoom} must be finite in [0.9, 1.25]', 'invalid_loopback_options')
	}
	rotate_deg := parse_opt_f32(m, 'rotate_deg_per_pass', f32(0.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_loopback_options')
	}
	if math.is_nan(f64(rotate_deg)) || math.is_inf(f64(rotate_deg), 0) || rotate_deg < -15.0
		|| rotate_deg > 15.0 {
		return infra.image_err_resp(.bad_request, 'rotate_deg_per_pass=${rotate_deg} must be finite in [-15.0, 15.0]', 'invalid_loopback_options')
	}
	color_lock := parse_opt_bool(m, 'color_lock', true) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_loopback_options')
	}
	timeout_ms := get_image_gen_timeout_ms(mut irh)
	min_budget_ms := i64(iterations) * min_loopback_ms_per_pass
	if timeout_ms < min_budget_ms {
		return infra.image_err_resp(.bad_request, 'iterations=${iterations} requires at least ${min_budget_ms}ms timeout budget (configured ${timeout_ms}ms)', 'invalid_loopback_options')
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	mut st := irh.image_state
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return infra.image_err_resp(.conflict, 'image generation cancelled', 'image_generation_cancelled')
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	st.mu.unlock()
	overall_deadline_ns := time.sys_mono_now() + timeout_ms * 1_000_000
	mut cur_px := init_px
	mut cur_b64 := base64.encode(imaging.encode_png(cur_px.pixels, cur_px.width, cur_px.height, cur_px.channels) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'encode_failed')
	})
	mut pass_rows := []string{cap: iterations}
	mut last_model := base.model
	mut last_arch := ''
	mut last_seed := base.seed
	mut total_ms := 0.0
	for k := 0; k < iterations; k++ {
		if get_image_interrupt_epoch(mut irh) != entry_epoch {
			return infra.image_err_resp(.conflict, 'loopback cancelled', 'image_generation_cancelled')
		}
		if time.sys_mono_now() >= overall_deadline_ns {
			return infra.image_err_resp(.request_timeout, 'Loopback exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		if k > 0 && (math.abs(f64(zoom) - 1.0) >= 1e-6 || math.abs(f64(rotate_deg)) >= 1e-6) {
			cur_px = imaging.rotate_and_zoom_lanczos3(&cur_px, zoom, rotate_deg) or {
				return infra.image_err_resp(.bad_request, err.msg(), 'loopback_transform_failed')
			}
			re_png := imaging.encode_png(cur_px.pixels, cur_px.width, cur_px.height, cur_px.channels) or {
				return infra.image_err_resp(.bad_request, err.msg(), 'encode_failed')
			}
			cur_b64 = base64.encode(re_png)
		}
		raw_str := f64(strength) * math.pow(f64(denoise_decay), f64(k))
		pass_str := f32(math.max(0.05, math.min(1.0, raw_str)))
		pass_seed := if base.seed >= 0 { base.seed + i64(k) } else { i64(-1) }
		pass_base := core.ImageGenRequest{
			...base
			n:             1
			seed:          pass_seed
			output_format: if k < iterations - 1 { core.OutputFormat.png } else { base.output_format }
		}
		edit_req := core.ImageEditRequest{
			base:      pass_base
			image_b64: cur_b64
			strength:  pass_str
		}
		// Lock only for the engine edit call so concurrent metadata/health/preprocess/cancel are not starved.
		st.mu.@lock()
		if get_image_interrupt_epoch(mut irh) != entry_epoch {
			st.mu.unlock()
			return infra.image_err_resp(.conflict, 'loopback cancelled', 'image_generation_cancelled')
		}
		if !st.enabled || st.engine == unsafe { nil } {
			st.mu.unlock()
			return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
		}
		rem_ns := overall_deadline_ns - time.sys_mono_now()
		if rem_ns <= 0 {
			st.mu.unlock()
			return infra.image_err_resp(.request_timeout, 'Loopback exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		rem_ms := (rem_ns + 999_999) / 1_000_000
		begin_image_gen_watchdog(mut irh, rem_ms)
		res := st.engine.edit(edit_req) or {
			timed_out, cancelled := end_image_gen_watchdog(mut irh, true, err.msg())
			update_image_health_snapshot_locked(st)
			st.mu.unlock()
			if timed_out {
				return infra.image_err_resp(.request_timeout, 'Loopback exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
			}
			if cancelled {
				return infra.image_err_resp(.conflict, err.msg(), 'image_generation_cancelled')
			}
			return infra.image_err_resp(.bad_request, err.msg(), 'loopback_failed')
		}
		timed_out, _ := end_image_gen_watchdog(mut irh, false, '')
		update_image_health_snapshot_locked(st)
		st.mu.unlock()
		if timed_out {
			return infra.image_err_resp(.request_timeout, 'Loopback exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		if res.images.len == 0 {
			return infra.image_err_resp(.bad_request, 'loopback pass ${k} returned no image', 'loopback_failed')
		}
		mut pass_px := imaging.decode_image(res.images[0].data) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'loopback_decode_failed')
		}
		if color_lock {
			pass_px = imaging.match_color_stats(&pass_px, &init_px, f32(1.0)) or {
				return infra.image_err_resp(.bad_request, err.msg(), 'color_lock_failed')
			}
		}
		cur_px = pass_px
		enc_png := imaging.encode_png(cur_px.pixels, cur_px.width, cur_px.height, cur_px.channels) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'encode_failed')
		}
		cur_b64 = base64.encode(enc_png)
		last_model = res.model
		last_arch = res.arch.str()
		last_seed = res.seed
		total_ms += res.duration_ms
		pass_rows << '{"pass":${k},"strength":${pass_str:.4f},"seed":${res.seed},"width":${cur_px.width},"height":${cur_px.height},"duration_ms":${res.duration_ms:.2f}}'
	}
	return infra.image_json_resp(.ok, '{"created":${time.now().unix()},"model":${wire.jstr(last_model)},"arch":${wire.jstr(last_arch)},"seed":${last_seed},"iterations_completed":${iterations},"duration_ms":${total_ms:.2f},"image_b64":${wire.jstr(cur_b64)},"mime_type":"image/png","width":${cur_px.width},"height":${cur_px.height},"color_lock":${color_lock},"passes":[${pass_rows.join(',')}],"data":[{"b64_json":${wire.jstr(cur_b64)},"mime_type":"image/png","width":${cur_px.width},"height":${cur_px.height},"channels":${cur_px.channels},"seed":${last_seed}}],"stateless":true}')
}

fn is_token_punct(b u8) bool {
	return b in [`,`, `.`, `!`, `?`, `;`, `:`, `(`, `)`, `[`, `]`, `{`, `}`, `<`, `>`, `/`, `\\`,
		`|`, `+`, `-`, `=`, `*`, `_`, `'`, `"`, u8(96), `~`, `@`, `#`, `$`, `%`, `^`, `&`]
}

fn approx_tokenize_segment(seg string) []string {
	mut tokens := []string{}
	trimmed := seg.trim_space()
	if trimmed.len == 0 {
		return tokens
	}
	mut word := []u8{}
	flush_word := fn (mut w []u8, mut out []string) {
		if w.len == 0 {
			return
		}
		// Split long words deterministically into ~4-char subword pieces (matching typical BPE fertility).
		mut pos := 0
		for pos < w.len {
			end := if pos + 4 <= w.len { pos + 4 } else { w.len }
			out << w[pos..end].bytestr()
			pos = end
		}
		w.clear()
	}
	for i := 0; i < trimmed.len; i++ {
		b := trimmed[i]
		if b == ` ` || b == `\t` || b == `\n` || b == `\r` {
			flush_word(mut word, mut tokens)
			continue
		}
		if is_token_punct(b) {
			flush_word(mut word, mut tokens)
			tokens << trimmed[i..i + 1]
			continue
		}
		word << b
	}
	flush_word(mut word, mut tokens)
	return tokens
}

fn split_prompt_on_break(prompt string) []string {
	segs := core.split_prompt_chunks_break(prompt)
	if segs.len == 0 {
		return ['']
	}
	return segs
}

fn diffusion_chunk_size_for_arch(arch string) int {
	return match arch.trim_space().to_lower() {
		'flux1', 'flux2', 'flux3_klein', 'sd35', 'qwen_image_21', 'qwen_image_v1' { 512 }
		else { 75 }
	}
}

fn (mut irh ImageRoutesHandler) handle_image_tokenize(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/tokenize', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	prompt := if v := m['prompt'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	if prompt.len > 65536 {
		return infra.image_err_resp(.bad_request, 'prompt exceeds 65536 byte limit', 'prompt_too_large')
	}
	model := if v := m['model'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	explicit_arch := if v := m['arch'] {
		if v is json2.Null { '' } else { v.str().trim_space().to_lower() }
	} else {
		''
	}
	resolved_arch := if explicit_arch.len > 0 {
		explicit_arch
	} else {
		lookup_image_model_arch(model)
	}
	chunk_size := diffusion_chunk_size_for_arch(resolved_arch)
	segments := split_prompt_on_break(prompt)
	mut chunk_rows := []string{}
	mut chunk_counts := []string{}
	mut total_tokens := 0
	mut chunk_idx := 0
	for seg in segments {
		toks := approx_tokenize_segment(seg)
		if toks.len == 0 {
			if segments.len == 1 {
				chunk_rows << '{"index":0,"text":"","token_count":0}'
				chunk_counts << '0'
			}
			continue
		}
		mut pos := 0
		for pos < toks.len {
			end := if pos + chunk_size <= toks.len { pos + chunk_size } else { toks.len }
			cnt := end - pos
			total_tokens += cnt
			chunk_text := if pos == 0 && end == toks.len {
				seg
			} else {
				toks[pos..end].join(' ')
			}
			chunk_rows << '{"index":${chunk_idx},"text":${wire.jstr(chunk_text)},"token_count":${cnt}}'
			chunk_counts << '${cnt}'
			chunk_idx++
			pos = end
		}
	}
	if chunk_rows.len == 0 {
		chunk_rows << '{"index":0,"text":"","token_count":0}'
		chunk_counts << '0'
	}
	return infra.image_json_resp(.ok, '{"arch":${wire.jstr(resolved_arch)},"tokenizer_mode":"word_subword_approx","chunk_size":${chunk_size},"total_tokens":${total_tokens},"chunk_count":${chunk_rows.len},"chunk_token_counts":[${chunk_counts.join(',')}],"chunks":[${chunk_rows.join(',')}],"stateless":true}')
}
