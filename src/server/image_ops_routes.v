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
		if s.len == 3 {
			rn := parse_hex_nibble(s[0]) or { return error('invalid hex color: ${any.str()}') }
			gn := parse_hex_nibble(s[1]) or { return error('invalid hex color: ${any.str()}') }
			bn := parse_hex_nibble(s[2]) or { return error('invalid hex color: ${any.str()}') }
			return [f32((rn << 4) | rn), f32((gn << 4) | gn), f32((bn << 4) | bn), f32(255)]!
		}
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
		mut max_v := 0.0
		mut has_frac := false
		mut c := [fallback[0], fallback[1], fallback[2], fallback[3]]!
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
			if fv > max_v {
				max_v = fv
			}
			if fv > 0.0 && fv < 1.0 {
				has_frac = true
			}
			c[i] = f32(fv)
		}
		if max_v <= 1.0 && has_frac {
			for i := 0; i < arr.len && i < 4; i++ {
				c[i] *= 255.0
			}
		}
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

fn lookup_op_field(p_map map[string]json2.Any, a_map map[string]json2.Any, top map[string]json2.Any, key string) ?json2.Any {
	if v := p_map[key] {
		if v !is json2.Null {
			return v
		}
	}
	if v := a_map[key] {
		if v !is json2.Null {
			return v
		}
	}
	if v := top[key] {
		if v !is json2.Null {
			return v
		}
	}
	return none
}

fn parse_opt_bool_any(v json2.Any, key string, fallback bool) !bool {
	if v is json2.Null {
		return fallback
	}
	if v !is bool {
		return error('${key} must be a boolean')
	}
	return v.bool()
}

fn find_canonical_server_op_numeric_params(op_name string) []string {
	norm := op_name.trim_space().to_lower()
	for spec in diffusion.canonical_image_op_schemas() {
		if spec.op == norm {
			return spec.numeric_params
		}
	}
	return []string{}
}

fn parse_liquify_stroke_kind(v json2.Any) !f32 {
	if json_is_numeric(v) {
		fv := v.f64()
		if math.is_nan(fv) || math.is_inf(fv, 0) {
			return error('stroke kind must be finite')
		}
		return f32(fv)
	}
	if v is string {
		return match v.str().trim_space().to_lower() {
			'', 'push', 'warp' { f32(0.0) }
			'bloat' { f32(1.0) }
			'pinch', 'pucker' { f32(2.0) }
			'swirl', 'twirl', 'twirl_cw' { f32(3.0) }
			'reconstruct' { f32(4.0) }
			'twirl_ccw' { f32(5.0) }
			else { return error('unsupported liquify stroke kind: ${v.str()}') }
		}
	}
	return error('stroke kind must be a string or number')
}

fn parse_opt_finite_f64(m map[string]json2.Any, keys []string, fallback f64) !f64 {
	for k in keys {
		if v := m[k] {
			if v is json2.Null {
				continue
			}
			if !json_is_numeric(v) {
				return error('field "${k}" must be numeric')
			}
			fv := v.f64()
			if math.is_nan(fv) || math.is_inf(fv, 0) {
				return error('field "${k}" must be finite')
			}
			return fv
		}
	}
	return fallback
}

fn parse_liquify_strokes_any(any json2.Any, img_w int, img_h int) ![]f32 {
	if any is json2.Null {
		return []f32{}
	}
	if any !is []json2.Any {
		return error('strokes must be an array')
	}
	arr := any.as_array()
	if arr.len == 0 {
		return []f32{}
	}
	if arr[0] !is map[string]json2.Any {
		return parse_flat_f32_array(any)
	}
	min_dim := if img_w < img_h { img_w } else { img_h }
	mut out := []f32{cap: arr.len * 7}
	for elem in arr {
		if elem !is map[string]json2.Any {
			return error('strokes array cannot mix objects and non-objects')
		}
		sm := elem.as_map()
		mut kind := f32(0.0)
		for kk in ['kind', 'mode', 'type'] {
			if kv := sm[kk] {
				if kv !is json2.Null {
					kind = parse_liquify_stroke_kind(kv)!
					break
				}
			}
		}
		mut rad := parse_opt_finite_f64(sm, ['radius', 'r'], 0.15)!
		if rad > 0.0 && rad <= 1.0 && min_dim > 1 {
			rad *= f64(min_dim)
		}
		strength := parse_opt_finite_f64(sm, ['strength', 'rate', 'pressure'], 0.5)!
		if pv := sm['points'] {
			if pv !is json2.Null {
				pts := parse_flat_f32_array(pv)!
				if pts.len < 2 || pts.len % 2 != 0 {
					return error('stroke "points" must have >= 2 numeric coordinates (even count)')
				}
				mut is_norm := img_w > 1 && img_h > 1
				for coord in pts {
					if coord < 0.0 || coord > 1.0 {
						is_norm = false
						break
					}
				}
				sx := if is_norm { f32(img_w) } else { f32(1.0) }
				sy := if is_norm { f32(img_h) } else { f32(1.0) }
				if pts.len == 2 {
					mut dx := parse_opt_finite_f64(sm, ['dx'], 0.0)!
					mut dy := parse_opt_finite_f64(sm, ['dy'], 0.0)!
					if is_norm && math.abs(dx) <= 1.0 && math.abs(dy) <= 1.0 {
						dx *= f64(img_w)
						dy *= f64(img_h)
					}
					out << [kind, pts[0] * sx, pts[1] * sy, f32(dx), f32(dy), f32(rad), f32(strength)]
				} else {
					n_pts := pts.len / 2
					for i := 0; i < n_pts - 1; i++ {
						cx := pts[i * 2] * sx
						cy := pts[i * 2 + 1] * sy
						nx := pts[(i + 1) * 2] * sx
						ny := pts[(i + 1) * 2 + 1] * sy
						out << [kind, cx, cy, nx - cx, ny - cy, f32(rad), f32(strength)]
					}
				}
				continue
			}
		}
		has_x := ('cx' in sm && sm['cx'] or { json2.Null{} } !is json2.Null)
			|| ('x' in sm && sm['x'] or { json2.Null{} } !is json2.Null)
		has_y := ('cy' in sm && sm['cy'] or { json2.Null{} } !is json2.Null)
			|| ('y' in sm && sm['y'] or { json2.Null{} } !is json2.Null)
		if !has_x || !has_y {
			return error('stroke object requires "points" or "cx"/"cy" ("x"/"y")')
		}
		mut cx := parse_opt_finite_f64(sm, ['cx', 'x'], 0.0)!
		mut cy := parse_opt_finite_f64(sm, ['cy', 'y'], 0.0)!
		mut dx := parse_opt_finite_f64(sm, ['dx'], 0.0)!
		mut dy := parse_opt_finite_f64(sm, ['dy'], 0.0)!
		if ('x2' in sm || 'y2' in sm) && 'dx' !in sm && 'dy' !in sm {
			x2 := parse_opt_finite_f64(sm, ['x2'], cx)!
			y2 := parse_opt_finite_f64(sm, ['y2'], cy)!
			dx = x2 - cx
			dy = y2 - cy
		}
		if img_w > 1 && img_h > 1 && cx >= 0.0 && cx <= 1.0 && cy >= 0.0 && cy <= 1.0
			&& math.abs(dx) <= 1.0 && math.abs(dy) <= 1.0 {
			cx *= f64(img_w)
			cy *= f64(img_h)
			dx *= f64(img_w)
			dy *= f64(img_h)
		}
		out << [kind, f32(cx), f32(cy), f32(dx), f32(dy), f32(rad), f32(strength)]
	}
	return out
}

fn parse_gradient_stops_any(any json2.Any) ![]f32 {
	if any is json2.Null {
		return []f32{}
	}
	if any !is []json2.Any {
		return error('stops must be an array')
	}
	arr := any.as_array()
	if arr.len == 0 {
		return []f32{}
	}
	if arr[0] !is map[string]json2.Any {
		return parse_flat_f32_array(any)
	}
	mut out := []f32{cap: arr.len * 5}
	for elem in arr {
		if elem !is map[string]json2.Any {
			return error('stops array cannot mix objects and non-objects')
		}
		em := elem.as_map()
		has_pos := ('pos' in em && em['pos'] or { json2.Null{} } !is json2.Null)
			|| ('offset' in em && em['offset'] or { json2.Null{} } !is json2.Null)
			|| ('t' in em && em['t'] or { json2.Null{} } !is json2.Null)
			|| ('position' in em && em['position'] or { json2.Null{} } !is json2.Null)
		if !has_pos {
			return error('gradient stop object requires "pos" or "offset"')
		}
		pos := parse_opt_finite_f64(em, ['pos', 'offset', 't', 'position'], 0.0)!
		mut c := [f32(0.0), 0.0, 0.0, 255.0]!
		if cv := em['color'] {
			if cv !is json2.Null {
				c = parse_color4_any(cv, c)!
			}
		} else if ('r' in em) && ('g' in em) && ('b' in em) {
			rv := parse_opt_finite_f64(em, ['r'], 0.0)!
			gv := parse_opt_finite_f64(em, ['g'], 0.0)!
			bv := parse_opt_finite_f64(em, ['b'], 0.0)!
			av := parse_opt_finite_f64(em, ['a'], 255.0)!
			if rv < 0.0 || rv > 255.0 || gv < 0.0 || gv > 255.0 || bv < 0.0 || bv > 255.0
				|| av < 0.0 || av > 255.0 {
				return error('gradient stop r/g/b/a must be in [0, 255]')
			}
			c = [f32(rv), f32(gv), f32(bv), f32(av)]!
			max_c := math.max(rv, math.max(gv, bv))
			has_frac := (rv > 0.0 && rv < 1.0) || (gv > 0.0 && gv < 1.0)
				|| (bv > 0.0 && bv < 1.0) || ('a' in em && av > 0.0 && av < 1.0)
			if max_c <= 1.0 && has_frac {
				c[0] *= 255.0
				c[1] *= 255.0
				c[2] *= 255.0
				if 'a' in em {
					c[3] *= 255.0
				}
			}
		} else {
			return error('gradient stop object requires "color" or "r"/"g"/"b"')
		}
		out << [f32(pos), c[0], c[1], c[2], c[3]]
	}
	return out
}

fn is_op_bool_flag_param(key string) bool {
	return key in ['monochrome', 'flip_h', 'flip_v', 'mixed_gradient', 'variance_mode',
		'color_adapt', 'field', 'freq_sep', 'normalized', 'pixel', 'pixels']
}

fn insert_op_numeric_param(mut params map[string]f64, k string, val json2.Any, numeric_params []string) ! {
	if k in numeric_params {
		if val is json2.Null {
			return
		}
		if val is bool && is_op_bool_flag_param(k) {
			params[k] = if val.bool() { 1.0 } else { 0.0 }
			return
		}
		if json_is_numeric(val) {
			fv := val.f64()
			if math.is_nan(fv) || math.is_inf(fv, 0) {
				return error('param "${k}" must be finite')
			}
			params[k] = fv
			return
		}
		return error('param "${k}" must be a finite number')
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
	numeric_params := find_canonical_server_op_numeric_params(op_name)
	mut p_map := map[string]json2.Any{}
	mut params := map[string]f64{}
	if pv := m['params'] {
		if pv !is map[string]json2.Any {
			return error('"params" must be a JSON object')
		}
		p_map = pv.as_map()
		for k, val in p_map {
			insert_op_numeric_param(mut params, k, val, numeric_params)!
		}
	}
	mut a_map := map[string]json2.Any{}
	if av := m['args'] {
		if av !is map[string]json2.Any {
			return error('"args" must be a JSON object')
		}
		a_map = av.as_map()
		for k, val in a_map {
			if k in params {
				continue
			}
			insert_op_numeric_param(mut params, k, val, numeric_params)!
		}
	}
	mut mode := ''
	for mk in ['mode', 'kind', 'action', 'type'] {
		if v := lookup_op_field(p_map, a_map, m, mk) {
			s := v.str().trim_space()
			if s.len > 0 {
				mode = s
				break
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
		insert_op_numeric_param(mut params, k, val, numeric_params)!
	}
	color := if cv := lookup_op_field(p_map, a_map, m, 'color') {
		parse_color4_any(cv, [f32(255.0), 255.0, 255.0, 255.0]!)!
	} else if ('r' in params) && ('g' in params) && ('b' in params) {
		a_val := if 'a' in params { params['a'] } else { 255.0 }
		if params['r'] < 0.0 || params['r'] > 255.0 || params['g'] < 0.0 || params['g'] > 255.0
			|| params['b'] < 0.0 || params['b'] > 255.0 || a_val < 0.0 || a_val > 255.0 {
			return error('color r/g/b/a components must be in [0, 255]')
		}
		mut c := [f32(params['r']), f32(params['g']), f32(params['b']), f32(a_val)]!
		max_c := math.max(params['r'], math.max(params['g'], params['b']))
		has_frac := (params['r'] > 0.0 && params['r'] < 1.0)
			|| (params['g'] > 0.0 && params['g'] < 1.0)
			|| (params['b'] > 0.0 && params['b'] < 1.0)
			|| ('a' in params && params['a'] > 0.0 && params['a'] < 1.0)
		if max_c <= 1.0 && has_frac {
			c[0] *= 255.0
			c[1] *= 255.0
			c[2] *= 255.0
			if 'a' in params {
				c[3] *= 255.0
			}
		}
		c
	} else {
		[f32(255.0), 255.0, 255.0, 255.0]!
	}
	color2 := if cv := lookup_op_field(p_map, a_map, m, 'color2') {
		parse_color4_any(cv, [f32(0.0), 0.0, 0.0, 255.0]!)!
	} else {
		[f32(0.0), 0.0, 0.0, 255.0]!
	}
	points := if pv := lookup_op_field(p_map, a_map, m, 'points') {
		parse_flat_f32_array(pv)!
	} else {
		[]f32{}
	}
	strokes := if sv := lookup_op_field(p_map, a_map, m, 'strokes') {
		parse_liquify_strokes_any(sv, img_w, img_h)!
	} else {
		[]f32{}
	}
	stops := if stv := lookup_op_field(p_map, a_map, m, 'stops') {
		parse_gradient_stops_any(stv)!
	} else {
		[]f32{}
	}
	curve_r := if rv := lookup_op_field(p_map, a_map, m, 'curve_r') {
		parse_flat_f32_array(rv)!
	} else {
		[]f32{}
	}
	curve_g := if gv := lookup_op_field(p_map, a_map, m, 'curve_g') {
		parse_flat_f32_array(gv)!
	} else {
		[]f32{}
	}
	curve_b := if bv := lookup_op_field(p_map, a_map, m, 'curve_b') {
		parse_flat_f32_array(bv)!
	} else {
		[]f32{}
	}
	mask_b := if mv := lookup_op_field(p_map, a_map, m, 'mask_b_b64') {
		raw_mb := mv.str().trim_space()
		if raw_mb.len == 0 {
			[]u8{}
		} else if op_name.to_lower() in ['comp.freq_color_lock', 'comp.over_linear',
			'comp.pyramid_blend', 'comp.gradient_clone'] {
			px_b := decode_bounded_image_b64(raw_mb, 'mask_b')!
			if px_b.width != img_w || px_b.height != img_h {
				return error('mask_b dimensions ${px_b.width}x${px_b.height} != image ${img_w}x${img_h}')
			}
			to_rgba_u8(px_b)!
		} else {
			decode_selection_mask_b64(raw_mb, img_w, img_h)!
		}
	} else {
		[]u8{}
	}
	invert := if iv := lookup_op_field(p_map, a_map, m, 'invert') {
		parse_opt_bool_any(iv, 'invert', false)!
	} else {
		false
	}
	contiguous := if cv := lookup_op_field(p_map, a_map, m, 'contiguous') {
		parse_opt_bool_any(cv, 'contiguous', true)!
	} else {
		true
	}
	use_selection := if uv := lookup_op_field(p_map, a_map, m, 'use_selection') {
		parse_opt_bool_any(uv, 'use_selection', true)!
	} else {
		true
	}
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
		live_trace_record_hit('image_op', parsed.op)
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

fn dispatch_image_ops_http_request(req http.Request) http.Response {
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

fn (mut h Handler) handle_image_ops_route(req http.Request) http.Response {
	return dispatch_image_ops_http_request(req)
}
