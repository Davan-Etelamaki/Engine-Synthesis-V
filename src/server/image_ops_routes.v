// Transactional HTTP route for POST /v1/image/ops.
// Lock-free from global_image_state.mu for all pure pixel/tone/fx/warp/draw/sel ops;
// acquires st.mu only when sel.subject dispatches to neural seg/depth preprocessors.
module server

import diffusion
import encoding.base64
import json2
import math
import net.http
import time

const image_ops_max_pixels = i64(16 * 1024 * 1024)
const image_ops_max_ops = 64
const image_ops_deadline_ns = i64(25) * 1_000_000_000

fn to_rgba_u8(px diffusion.DecodedPixels) ![]u8 {
	n := px.width * px.height
	if px.channels == 4 {
		return px.pixels
	}
	if px.channels == 3 {
		mut out := []u8{len: n * 4}
		for i := 0; i < n; i++ {
			out[i * 4] = px.pixels[i * 3]
			out[i * 4 + 1] = px.pixels[i * 3 + 1]
			out[i * 4 + 2] = px.pixels[i * 3 + 2]
			out[i * 4 + 3] = 255
		}
		return out
	}
	if px.channels == 1 {
		mut out := []u8{len: n * 4}
		for i := 0; i < n; i++ {
			v := px.pixels[i]
			out[i * 4] = v
			out[i * 4 + 1] = v
			out[i * 4 + 2] = v
			out[i * 4 + 3] = 255
		}
		return out
	}
	return error('unsupported channel count: ${px.channels}')
}

fn decode_selection_mask_b64(raw_b64 string, expected_w int, expected_h int) ![]u8 {
	if raw_b64.trim_space().len == 0 {
		return []u8{}
	}
	px := decode_bounded_image_b64(raw_b64, 'selection')!
	if px.width != expected_w || px.height != expected_h {
		return error('selection mask dimensions ${px.width}x${px.height} != image ${expected_w}x${expected_h}')
	}
	n := expected_w * expected_h
	mut out := []u8{len: n}
	if px.channels == 1 {
		return px.pixels
	}
	for i := 0; i < n; i++ {
		out[i] = px.pixels[i * px.channels]
	}
	return out
}

fn encode_selection_mask_b64(sel []u8, w int, h int) !string {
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
	png := diffusion.encode_png(rgb, w, h, 3)!
	return base64.encode(png)
}

fn parse_hex_nibble(ch u8) !u8 {
	if ch >= `0` && ch <= `9` {
		return ch - `0`
	}
	if ch >= `a` && ch <= `f` {
		return ch - `a` + 10
	}
	if ch >= `A` && ch <= `F` {
		return ch - `A` + 10
	}
	return error('invalid hex digit')
}

fn parse_hex_byte(hi u8, lo u8) !u8 {
	h := parse_hex_nibble(hi)!
	l := parse_hex_nibble(lo)!
	return (h << 4) | l
}

fn parse_color4_any(any json2.Any, fallback [4]f32) ![4]f32 {
	if any is json2.Null {
		return fallback
	}
	if any is string {
		s := any.str().trim_space().trim_left('#')
		if s.len == 6 || s.len == 8 {
			r := parse_hex_byte(s[0], s[1]) or { return error('invalid hex color: ${any.str()}') }
			g := parse_hex_byte(s[2], s[3]) or { return error('invalid hex color: ${any.str()}') }
			b := parse_hex_byte(s[4], s[5]) or { return error('invalid hex color: ${any.str()}') }
			a := if s.len == 8 {
				parse_hex_byte(s[6], s[7]) or { return error('invalid hex color: ${any.str()}') }
			} else {
				u8(255)
			}
			return [f32(r), f32(g), f32(b), f32(a)]!
		}
		return error('invalid hex color: ${any.str()}')
	}
	if any is []json2.Any {
		arr := any.as_array()
		if arr.len < 3 {
			return error('color array requires at least 3 components')
		}
		for i := 0; i < arr.len && i < 4; i++ {
			if !json_is_numeric(arr[i]) {
				return error('color array components must be numeric')
			}
			fv := arr[i].f64()
			if math.is_nan(fv) || math.is_inf(fv, 0) {
				return error('color array components must be finite')
			}
			if fv < 0.0 || fv > 255.0 {
				return error('color array components must be in [0, 255]')
			}
		}
		mut c := [f32(arr[0].f64()), f32(arr[1].f64()), f32(arr[2].f64()),
			if arr.len >= 4 { f32(arr[3].f64()) } else { fallback[3] }]!
		return c
	}
	return error('color must be hex string or [r,g,b(,a)] array')
}

fn parse_flat_f32_array(any json2.Any) ![]f32 {
	if any is json2.Null {
		return []f32{}
	}
	if any !is []json2.Any {
		return error('expected numeric array')
	}
	arr := any.as_array()
	mut out := []f32{cap: arr.len * 2}
	for elem in arr {
		if elem is []json2.Any {
			for sub in elem.as_array() {
				if !json_is_numeric(sub) {
					return error('expected numeric element in nested array')
				}
				fv := sub.f64()
				if math.is_nan(fv) || math.is_inf(fv, 0) {
					return error('expected finite numeric element in nested array')
				}
				out << f32(fv)
			}
		} else {
			if !json_is_numeric(elem) {
				return error('expected numeric element in array')
			}
			fv := elem.f64()
			if math.is_nan(fv) || math.is_inf(fv, 0) {
				return error('expected finite numeric element in array')
			}
			out << f32(fv)
		}
	}
	return out
}

fn parse_image_op_item(raw json2.Any, img_w int, img_h int) !diffusion.ImageOpItem {
	if raw !is map[string]json2.Any {
		return error('each op entry must be a JSON object')
	}
	m := raw.as_map()
	op_name := (m['op'] or { return error('op entry missing "op" field') }).str().trim_space()
	if op_name.len == 0 {
		return error('op entry has empty "op" field')
	}
	if !diffusion.is_canonical_server_op(op_name) {
		return error('unknown image op: ${op_name}')
	}
	mut mode := ''
	for mk in ['mode', 'kind', 'action', 'type'] {
		if v := m[mk] {
			if v !is json2.Null {
				s := v.str().trim_space()
				if s.len > 0 {
					mode = s
					break
				}
			}
		}
	}
	mut params := map[string]f64{}
	if pv := m['params'] {
		if pv !is map[string]json2.Any {
			return error('"params" must be a JSON object')
		}
		for k, val in pv.as_map() {
			if val is bool {
				params[k] = if val.bool() { 1.0 } else { 0.0 }
			} else if json_is_numeric(val) {
				fv := val.f64()
				if math.is_nan(fv) || math.is_inf(fv, 0) {
					return error('param "${k}" must be finite')
				}
				params[k] = fv
			} else if val !is json2.Null && val !is string && val !is []json2.Any
				&& val !is map[string]json2.Any {
				return error('param "${k}" must be a finite number or boolean')
			}
		}
	}
	if av := m['args'] {
		if av !is map[string]json2.Any {
			return error('"args" must be a JSON object')
		}
		for k, val in av.as_map() {
			if k in params {
				continue
			}
			if val is bool {
				params[k] = if val.bool() { 1.0 } else { 0.0 }
			} else if json_is_numeric(val) {
				fv := val.f64()
				if math.is_nan(fv) || math.is_inf(fv, 0) {
					return error('param "${k}" must be finite')
				}
				params[k] = fv
			} else if val !is json2.Null && val !is string && val !is []json2.Any
				&& val !is map[string]json2.Any {
				return error('param "${k}" must be a finite number or boolean')
			}
		}
	}
	// Also accept top-level numeric scalar fields for ergonomics.
	reserved := ['op', 'mode', 'kind', 'action', 'type', 'params', 'args', 'color', 'color2',
		'points', 'strokes', 'stops', 'curve_r', 'curve_g', 'curve_b', 'mask_b_b64', 'invert',
		'contiguous', 'use_selection']
	for k, val in m {
		if k in reserved || k in params {
			continue
		}
		if val is bool {
			params[k] = if val.bool() { 1.0 } else { 0.0 }
		} else if json_is_numeric(val) {
			fv := val.f64()
			if math.is_nan(fv) || math.is_inf(fv, 0) {
				return error('param "${k}" must be finite')
			}
			params[k] = fv
		} else if val !is json2.Null && val !is string && val !is []json2.Any
			&& val !is map[string]json2.Any {
			return error('param "${k}" must be a finite number or boolean')
		}
	}
	color := if cv := m['color'] {
		parse_color4_any(cv, [f32(255.0), 255.0, 255.0, 255.0]!)!
	} else {
		[f32(255.0), 255.0, 255.0, 255.0]!
	}
	color2 := if cv := m['color2'] {
		parse_color4_any(cv, [f32(0.0), 0.0, 0.0, 255.0]!)!
	} else {
		[f32(0.0), 0.0, 0.0, 255.0]!
	}
	points := if pv := m['points'] { parse_flat_f32_array(pv)! } else { []f32{} }
	strokes := if sv := m['strokes'] { parse_flat_f32_array(sv)! } else { []f32{} }
	stops := if stv := m['stops'] { parse_flat_f32_array(stv)! } else { []f32{} }
	curve_r := if rv := m['curve_r'] { parse_flat_f32_array(rv)! } else { []f32{} }
	curve_g := if gv := m['curve_g'] { parse_flat_f32_array(gv)! } else { []f32{} }
	curve_b := if bv := m['curve_b'] { parse_flat_f32_array(bv)! } else { []f32{} }
	mask_b := if mv := m['mask_b_b64'] {
		if mv is json2.Null { []u8{} } else { decode_selection_mask_b64(mv.str(), img_w, img_h)! }
	} else {
		[]u8{}
	}
	invert := parse_opt_bool(m, 'invert', false)!
	contiguous := parse_opt_bool(m, 'contiguous', true)!
	use_selection := parse_opt_bool(m, 'use_selection', true)!
	return diffusion.ImageOpItem{
		op:            op_name
		mode:          mode
		params:        params
		color:         color
		color2:        color2
		points:        points
		strokes:       strokes
		stops:         stops
		curve_r:       curve_r
		curve_g:       curve_g
		curve_b:       curve_b
		mask_b:        mask_b
		invert:        invert
		contiguous:    contiguous
		use_selection: use_selection
	}
}

fn try_neural_subject_mask_with_ctx(rgba []u8, w int, h int, deadline_ns i64, entry_epoch i64) ![]u8 {
	if get_image_interrupt_epoch() != entry_epoch {
		return error('image_ops cancelled before subject mask')
	}
	if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
		return error('image_ops deadline exceeded before subject mask')
	}
	mut st := unsafe { global_image_state }
	st.mu.@lock()
	if get_image_interrupt_epoch() != entry_epoch {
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
	ready := st.engine.ready_neural_preprocessors()
	// Never threshold colorized ADE20K seg RGB palette luminance (bright sky/walls/floor
	// would falsely become foreground). Use depth only when ready; otherwise fail cleanly
	// so execute_image_ops_batch falls back to the classical border-flood-fill path.
	if 'depth' !in ready {
		st.mu.unlock()
		return error('neural_subject_mask_unavailable: raw class-id seg mask unavailable and depth not ready')
	}
	kind := diffusion.PreprocessorKind.depth
	mut rgb := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		rgb[i * 3] = rgba[i * 4]
		rgb[i * 3 + 1] = rgba[i * 4 + 1]
		rgb[i * 3 + 2] = rgba[i * 4 + 2]
	}
	png := diffusion.encode_png(rgb, w, h, 3) or {
		st.mu.unlock()
		return err
	}
	enc := st.engine.preprocess_image(base64.encode(png), kind, diffusion.PreprocParams{}) or {
		st.mu.unlock()
		return err
	}
	st.mu.unlock()
	dec := diffusion.decode_image(enc.data)!
	if dec.width != w || dec.height != h {
		return error('neural preprocessor returned mismatched dimensions')
	}
	mask := depth_map_to_subject_mask(dec.pixels, dec.channels, w, h)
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

fn try_neural_subject_mask(rgba []u8, w int, h int) ![]u8 {
	return try_neural_subject_mask_with_ctx(rgba, w, h, 0, get_image_interrupt_epoch())
}

fn image_ops_err_json(op_idx int, op_name string, reason string) string {
	return '{"ok":false,"error_op_index":${op_idx},"op":${jstr(op_name)},"reason":${jstr(reason)}}'
}

pub fn handle_image_ops(body string) (int, string) {
	t0 := time.now()
	deadline_ns := time.sys_mono_now() + image_ops_deadline_ns
	m := decode_json_object(body) or {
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
	if ops_arr.len > image_ops_max_ops {
		return 400, image_ops_err_json(-1, '', 'ops array exceeds max ${image_ops_max_ops} items')
	}
	mut ops := []diffusion.ImageOpItem{cap: ops_arr.len}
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
		ops << parsed
	}
	if time.sys_mono_now() >= deadline_ns {
		return 504, image_ops_err_json(-1, '', 'image_ops deadline exceeded before execution')
	}
	entry_epoch := get_image_interrupt_epoch()
	req := diffusion.ImageOpBatchRequest{
		rgba:       rgba
		width:      px.width
		height:     px.height
		selection:  sel
		ops:        ops
		subject_fn: if needs_subject {
			fn [deadline_ns, entry_epoch] (img_rgba []u8, img_w int, img_h int) ![]u8 {
				return try_neural_subject_mask_with_ctx(img_rgba, img_w, img_h, deadline_ns, entry_epoch)
			}
		} else {
			unsafe { nil }
		}
	}
	res := diffusion.execute_image_ops_batch(req)
	if !res.ok {
		return 400, image_ops_err_json(res.error_op_index, res.error_op, res.error_reason)
	}
	if time.sys_mono_now() >= deadline_ns {
		return 504, image_ops_err_json(-1, '', 'image_ops deadline exceeded during execution')
	}
	out_png := diffusion.encode_png(res.rgba, res.width, res.height, 4) or {
		return 500, image_ops_err_json(-1, '', 'encode output png failed: ${err.msg()}')
	}
	out_sel_b64 := encode_selection_mask_b64(res.selection, res.width, res.height) or {
		return 500, image_ops_err_json(-1, '', 'encode selection png failed: ${err.msg()}')
	}
	elapsed_ms := f64(time.since(t0).microseconds()) / 1000.0
	resp_body := '{"ok":true,"image_b64":${jstr(base64.encode(out_png))},"width":${res.width},"height":${res.height},"selection_b64":${jstr(out_sel_b64)},"selection_active":${res.selection_active},"selection_coverage":${res.selection_coverage:.6f},"selection_bbox":[${res.selection_bbox[0]},${res.selection_bbox[1]},${res.selection_bbox[2]},${res.selection_bbox[3]}],"applied_count":${res.applied_count},"latency_ms":${elapsed_ms:.3f}}'
	return 200, resp_body
}

fn (mut h Handler) handle_image_ops_route(req http.Request) http.Response {
	if req.method != .post {
		return image_err_resp(.method_not_allowed, 'POST required on /v1/image/ops', 'method_not_allowed')
	}
	code, resp_json := handle_image_ops(req.data)
	status := match code {
		200 { http.Status.ok }
		400 { http.Status.bad_request }
		504 { http.Status.gateway_timeout }
		else { http.Status.internal_server_error }
	}
	return image_json_resp(status, resp_json)
}
