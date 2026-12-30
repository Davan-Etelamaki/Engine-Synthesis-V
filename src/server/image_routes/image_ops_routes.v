// Transactional HTTP route for POST /v1/image/ops.
// Lock-free from global_image_state.mu for all pure pixel/tone/fx/warp/draw/sel ops;
// acquires st.mu only when sel.subject dispatches to neural seg/depth preprocessors.
module image_routes
import server.image_agent
import server.infra
import server.wire

import diffusion.core
import diffusion.engine
import diffusion.imaging
import diffusion.ops
import diffusion.preproc
import encoding.base64
import json2
import net.http
import time

const image_ops_max_pixels = i64(16 * 1024 * 1024)
const image_ops_deadline_ns = i64(25) * 1_000_000_000

pub fn to_rgba_u8(px core.DecodedPixels) ![]u8 {
	return imaging.to_rgba_u8(px)
}

pub fn decode_selection_mask_b64(raw_b64 string, expected_w int, expected_h int) ![]u8 {
	return imaging.decode_selection_mask_b64(raw_b64, expected_w, expected_h)
}

pub fn encode_selection_mask_b64(sel []u8, w int, h int) !string {
	if sel.len != w * h || w <= 0 || h <= 0 {
		return ''
	}
	mut rgb := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		v := sel[i]
		rgb[i * 3] = v
		rgb[i * 3 + 1] = v
		rgb[i * 3 + 2] = v
	}
	png := imaging.encode_png(rgb, w, h, 3)!
	return base64.encode(png)
}

pub fn parse_image_op_item(raw json2.Any, img_w int, img_h int) !ops.ImageOpItem {
	return image_agent.parse_image_op_item(raw, img_w, img_h)
}

fn clear_preproc_cache_locked(mut st ImageServerState) {
	if st.preproc_cache != unsafe { nil } {
		st.preproc_cache.clear()
		st.preproc_cache = unsafe { nil }
	}
}

// run_image_preprocess_outside_mu holds st.mu only briefly to snapshot engine refs
// and update counters/health snapshots, running decode/preprocess/PNG-encode under preproc_mu.
fn (mut irh ImageRoutesHandler) run_image_preprocess_outside_mu(img_b64 string, kind core.PreprocessorKind, params core.PreprocParams, entry_epoch i64) (core.EncodedImage, string, string) {
	mut st := irh.image_state
	// Global lock order: st.preproc_mu -> st.mu.
	st.preproc_mu.@lock()
	defer {
		st.preproc_mu.unlock()
	}
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return core.EncodedImage{}, 'cancelled', 'image generation cancelled'
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return core.EncodedImage{}, 'unavailable', 'Image engine not configured'
	}
	eng_ptr := st.engine
	cn_dir := st.engine.cfg.controlnet_dir
	st.mu.unlock()

	if st.preproc_cache == unsafe { nil } {
		st.preproc_cache = &preproc.NeuralPreprocCache{}
	}
	cancel_cb := fn [mut irh, entry_epoch] () bool {
		return get_image_interrupt_epoch(mut irh) != entry_epoch
	}
	mut failed := false
	mut fail_msg := ''
	enc := engine.preprocess_image_b64(mut st.preproc_cache, cn_dir, cancel_cb, img_b64, kind,
		params) or {
		failed = true
		fail_msg = err.msg()
		core.EncodedImage{}
	}
	st.mu.@lock()
	if st.enabled && st.engine == eng_ptr {
		if failed {
			st.engine.errors_total++
		} else {
			st.engine.preproc_total++
		}
		update_image_health_snapshot_locked(st)
	}
	st.mu.unlock()
	if failed {
		return core.EncodedImage{}, 'preprocess_failed', fail_msg
	}
	return enc, '', ''
}

fn try_neural_subject_mask_with_ctx(mut irh ImageRoutesHandler, rgba []u8, w int, h int, deadline_ns i64, entry_epoch i64) ![]u8 {
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		return error('image_ops cancelled before subject mask')
	}
	if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
		return error('image_ops deadline exceeded before subject mask')
	}
	if w <= 0 || h <= 0 || i64(w) * i64(h) > image_ops_max_pixels || rgba.len != w * h * 4 {
		return error('invalid RGBA buffer for subject mask: ${w}x${h}')
	}
	mut rgb := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		rgb[i * 3] = rgba[i * 4]
		rgb[i * 3 + 1] = rgba[i * 4 + 1]
		rgb[i * 3 + 2] = rgba[i * 4 + 2]
	}
	mut st := irh.image_state
	// Global lock order: st.preproc_mu -> st.mu.
	st.preproc_mu.@lock()
	defer {
		st.preproc_mu.unlock()
	}
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return error('image_ops cancelled while waiting for engine')
	}
	if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
		st.mu.unlock()
		return error('image_ops deadline exceeded while waiting for engine')
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return error('engine unavailable')
	}
	eng_ptr := st.engine
	cn_dir := st.engine.cfg.controlnet_dir
	st.mu.unlock()

	if st.preproc_cache == unsafe { nil } {
		st.preproc_cache = &preproc.NeuralPreprocCache{}
	}
	ready := st.preproc_cache.ready_neural_preprocessors(cn_dir)
	// Never threshold colorized ADE20K seg RGB palette luminance (bright sky/walls/floor
	// would falsely become foreground). Use depth only when ready; otherwise fail cleanly
	// so execute_image_ops_batch falls back to the classical border-flood-fill path.
	if 'depth' !in ready {
		return error('neural_subject_mask_unavailable: raw class-id seg mask unavailable and depth not ready')
	}
	cancel_cb := fn [mut irh, entry_epoch, deadline_ns] () bool {
		if get_image_interrupt_epoch(mut irh) != entry_epoch {
			return true
		}
		return deadline_ns > 0 && time.sys_mono_now() >= deadline_ns
	}
	mut failed := false
	mut fail_msg := ''
	depth_rgb := st.preproc_cache.run_preproc_rgb(cn_dir, cancel_cb, .depth, rgb, h, w,
		&core.PreprocParams{}) or {
		failed = true
		fail_msg = err.msg()
		[]u8{}
	}
	st.mu.@lock()
	if st.enabled && st.engine == eng_ptr {
		if failed {
			st.engine.errors_total++
		} else {
			st.engine.preproc_total++
		}
		update_image_health_snapshot_locked(st)
	}
	st.mu.unlock()
	if failed {
		return error(fail_msg)
	}
	if depth_rgb.len != w * h * 3 {
		return error('neural preprocessor returned mismatched dimensions')
	}
	mask := depth_map_to_subject_mask(depth_rgb, 3, w, h)
	if mask.len != w * h || !mask.any(it > 0) {
		return error('neural_subject_mask_flat: depth map produced empty mask')
	}
	return mask
}

fn depth_map_to_subject_mask(pixels []u8, channels int, w int, h int) []u8 {
	n := w * h
	if n <= 0 || channels <= 0 || pixels.len < n * channels {
		return []u8{}
	}
	mut luma_buf := []u8{len: n}
	mut border_hist := [256]int{}
	mut border_count := 0
	mut max_luma := 0
	for y := 0; y < h; y++ {
		is_tb := y == 0 || y == h - 1
		for x := 0; x < w; x++ {
			i := y * w + x
			base := i * channels
			r := int(pixels[base])
			g := if channels >= 2 { int(pixels[base + 1]) } else { r }
			b := if channels >= 3 { int(pixels[base + 2]) } else { r }
			luma := (r * 77 + g * 150 + b * 29) >> 8
			luma_buf[i] = u8(luma)
			if luma > max_luma {
				max_luma = luma
			}
			if is_tb || x == 0 || x == w - 1 {
				border_hist[luma]++
				border_count++
			}
		}
	}
	mut border_p50 := 0
	if border_count > 0 {
		target := (border_count + 1) / 2
		mut acc := 0
		for v := 0; v < 256; v++ {
			acc += border_hist[v]
			if acc >= target {
				border_p50 = v
				break
			}
		}
	}
	spread := max_luma - border_p50
	mut mask := []u8{len: n}
	// Guard flat or nearly uniform depth maps so they do not select the whole image.
	if spread < 24 {
		return mask
	}
	margin := if spread / 3 > 24 { spread / 3 } else { 24 }
	raw_thr := border_p50 + margin
	thr := if raw_thr > 255 { 255 } else { raw_thr }
	for i := 0; i < n; i++ {
		mask[i] = if int(luma_buf[i]) >= thr { u8(255) } else { u8(0) }
	}
	return mask
}

pub fn try_neural_subject_mask(mut irh ImageRoutesHandler, rgba []u8, w int, h int) ![]u8 {
	return try_neural_subject_mask_with_ctx(mut irh, rgba, w, h, 0, get_image_interrupt_epoch(mut irh))
}

fn image_ops_err_json(op_idx int, op_name string, reason string) string {
	return '{"ok":false,"error_op_index":${op_idx},"op":${wire.jstr(op_name)},"reason":${wire.jstr(reason)}}'
}

pub fn handle_image_ops_with_state(mut irh ImageRoutesHandler, body string) (int, string) {
	t0 := time.now()
	deadline_ns := time.sys_mono_now() + image_ops_deadline_ns
	m := wire.decode_json_object(body) or {
		return 400, image_ops_err_json(-1, '', 'Invalid JSON body')
	}
	img_b64 := if v := m['image_b64'] {
		if v is json2.Null { '' } else { v.str() }
	} else if v := m['image'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	px := decode_bounded_image_b64(img_b64, 'image_ops') or {
		return 400, image_ops_err_json(-1, '', err.msg())
	}
	if px.width <= 0 || px.height <= 0 || i64(px.width) * i64(px.height) > image_ops_max_pixels {
		return 400, image_ops_err_json(-1, '', 'image dimensions exceed ${image_ops_max_pixels} pixel limit')
	}
	rgba := to_rgba_u8(px) or {
		return 400, image_ops_err_json(-1, '', err.msg())
	}
	sel_b64 := if v := m['selection_b64'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	sel := decode_selection_mask_b64(sel_b64, px.width, px.height) or {
		return 400, image_ops_err_json(-1, '', err.msg())
	}
	ops_raw := m['ops'] or {
		return 400, image_ops_err_json(-1, '', 'Missing "ops" array')
	}
	if ops_raw !is []json2.Any {
		return 400, image_ops_err_json(-1, '', '"ops" must be a JSON array')
	}
	ops_arr := ops_raw.as_array()
	if ops_arr.len > ops.image_ops_max_ops {
		return 400, image_ops_err_json(-1, '', 'ops array exceeds max ${ops.image_ops_max_ops} items')
	}
	mut parsed_ops := []ops.ImageOpItem{cap: ops_arr.len}
	mut needs_subject := false
	for idx, raw_item in ops_arr {
		if time.sys_mono_now() >= deadline_ns {
			return 504, image_ops_err_json(idx, '', 'image_ops deadline exceeded')
		}
		parsed := parse_image_op_item(raw_item, px.width, px.height) or {
			op_label := if raw_item is map[string]json2.Any {
				if v := raw_item.as_map()['op'] { v.str() } else { '' }
			} else {
				''
			}
			return 400, image_ops_err_json(idx, op_label, err.msg())
		}
		if parsed.op.to_lower() == 'sel.subject' {
			needs_subject = true
		}
		if irh.infra_st != unsafe { nil } {
			infra.live_trace_record_hit(mut irh.infra_st, 'image_op', parsed.op)
		}
		parsed_ops << parsed
	}
	if time.sys_mono_now() >= deadline_ns {
		return 504, image_ops_err_json(-1, '', 'image_ops deadline exceeded before execution')
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	req := ops.ImageOpBatchRequest{
		rgba:       rgba
		width:      px.width
		height:     px.height
		selection:  sel
		ops:        parsed_ops
		subject_fn: if needs_subject {
			fn [mut irh, deadline_ns, entry_epoch] (img_rgba []u8, img_w int, img_h int) ![]u8 {
				return try_neural_subject_mask_with_ctx(mut irh, img_rgba, img_w, img_h, deadline_ns, entry_epoch)
			}
		} else {
			unsafe { nil }
		}
	}
	res := ops.execute_image_ops_batch(req)
	if !res.ok {
		return 400, image_ops_err_json(res.error_op_index, res.error_op, res.error_reason)
	}
	if time.sys_mono_now() >= deadline_ns {
		return 504, image_ops_err_json(-1, '', 'image_ops deadline exceeded during execution')
	}
	out_png := imaging.encode_png(res.rgba, res.width, res.height, 4) or {
		return 500, image_ops_err_json(-1, '', 'encode output png failed: ${err.msg()}')
	}
	out_sel_b64 := encode_selection_mask_b64(res.selection, res.width, res.height) or {
		return 500, image_ops_err_json(-1, '', 'encode selection png failed: ${err.msg()}')
	}
	elapsed_ms := f64(time.since(t0).microseconds()) / 1000.0
	resp_body := '{"ok":true,"image_b64":${wire.jstr(base64.encode(out_png))},"width":${res.width},"height":${res.height},"selection_b64":${wire.jstr(out_sel_b64)},"selection_active":${res.selection_active},"selection_coverage":${res.selection_coverage:.6f},"selection_bbox":[${res.selection_bbox[0]},${res.selection_bbox[1]},${res.selection_bbox[2]},${res.selection_bbox[3]}],"applied_count":${res.applied_count},"latency_ms":${elapsed_ms:.3f}}'
	return 200, resp_body
}

fn dispatch_image_ops_http_request(mut irh ImageRoutesHandler, req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/ops', 'method_not_allowed')
	}
	code, resp_json := handle_image_ops_with_state(mut irh, req.data)
	status := match code {
		200 { http.Status.ok }
		400 { http.Status.bad_request }
		504 { http.Status.gateway_timeout }
		else { http.Status.internal_server_error }
	}
	return infra.image_json_resp(status, resp_json)
}

fn (mut irh ImageRoutesHandler) handle_image_ops_route(req http.Request) http.Response {
	return dispatch_image_ops_http_request(mut irh, req)
}
