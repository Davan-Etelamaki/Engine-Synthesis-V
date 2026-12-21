// Transactional HTTP route for POST /v1/image/ops.
// Lock-free from global_image_state.mu for all pure pixel/tone/fx/warp/draw/sel ops;
// acquires st.mu only when sel.subject dispatches to neural seg/depth preprocessors.
module server

import diffusion
import encoding.base64
import json2
import net.http
import time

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

fn parse_color4_any(any json2.Any, fallback [4]f32) ![4]f32 {
	if any is json2.Null {
		return fallback
	}
	if any is string {
		s := any.str().trim_space().trim_left('#')
		if s.len == 6 || s.len == 8 {
			r := ('0x' + s[0..2]).int()
			g := ('0x' + s[2..4]).int()
			b := ('0x' + s[4..6]).int()
			a := if s.len == 8 { ('0x' + s[6..8]).int() } else { 255 }
			return [f32(r), f32(g), f32(b), f32(a)]!
		}
		return error('invalid hex color: ${any.str()}')
	}
	if any is []json2.Any {
		arr := any.as_array()
		if arr.len < 3 {
			return error('color array requires at least 3 components')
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
				out << f32(sub.f64())
			}
		} else {
			if !json_is_numeric(elem) {
				return error('expected numeric element in array')
			}
			out << f32(elem.f64())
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
		if pv is map[string]json2.Any {
			for k, val in pv.as_map() {
				if val !is json2.Null && val !is string && val !is []json2.Any
					&& val !is map[string]json2.Any {
					if val is bool {
						params[k] = if val.bool() { 1.0 } else { 0.0 }
					} else {
						params[k] = val.f64()
					}
				}
			}
		}
	}
	// Also accept top-level numeric scalar fields for ergonomics.
	reserved := ['op', 'mode', 'kind', 'action', 'type', 'params', 'color', 'color2', 'points',
		'strokes', 'stops', 'curve_r', 'curve_g', 'curve_b', 'mask_b_b64', 'invert', 'contiguous',
		'use_selection']
	for k, val in m {
		if k in reserved || k in params {
			continue
		}
		if val !is json2.Null && val !is string && val !is []json2.Any && val !is map[string]json2.Any {
			if val is bool {
				params[k] = if val.bool() { 1.0 } else { 0.0 }
			} else {
				params[k] = val.f64()
			}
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

fn try_neural_subject_mask(rgba []u8, w int, h int) ![]u8 {
	mut st := unsafe { global_image_state }
	st.mu.@lock()
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return error('engine unavailable')
	}
	ready := st.engine.ready_neural_preprocessors()
	kind := if 'seg' in ready {
		diffusion.PreprocessorKind.seg
	} else if 'depth' in ready {
		diffusion.PreprocessorKind.depth
	} else {
		st.mu.unlock()
		return error('no neural seg/depth preprocessor ready')
	}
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
	mut mask := []u8{len: w * h}
	for i := 0; i < w * h; i++ {
		r := int(dec.pixels[i * dec.channels])
		g := if dec.channels >= 2 { int(dec.pixels[i * dec.channels + 1]) } else { r }
		b := if dec.channels >= 3 { int(dec.pixels[i * dec.channels + 2]) } else { r }
		luma := (r * 77 + g * 150 + b * 29) >> 8
		mask[i] = if luma >= 96 { u8(255) } else { u8(0) }
	}
	return mask
}

fn image_ops_err_json(op_idx int, op_name string, reason string) string {
	return '{"ok":false,"error_op_index":${op_idx},"op":${jstr(op_name)},"reason":${jstr(reason)}}'
}

pub fn handle_image_ops(body string) (int, string) {
	t0 := time.now()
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
	mut ops := []diffusion.ImageOpItem{cap: ops_arr.len}
	mut needs_subject := false
	for idx, raw_item in ops_arr {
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
	req := diffusion.ImageOpBatchRequest{
		rgba:       rgba
		width:      px.width
		height:     px.height
		selection:  sel
		ops:        ops
		subject_fn: if needs_subject { try_neural_subject_mask } else { unsafe { nil } }
	}
	res := diffusion.execute_image_ops_batch(req)
	if !res.ok {
		return 400, image_ops_err_json(res.error_op_index, res.error_op, res.error_reason)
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
		else { http.Status.internal_server_error }
	}
	return image_json_resp(status, resp_json)
}
