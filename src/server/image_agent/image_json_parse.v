// Shared JSON parsers for image pixel/selection ops and ControlNet units,
// owned by image_agent and re-exported by image_routes compatibility wrappers.
module image_agent

import diffusion.core
import diffusion.imaging
import diffusion.ops
import json2
import math
import server.infra

pub fn parse_opt_f32(m map[string]json2.Any, key string, fallback f32) !f32 {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if !infra.json_is_numeric(v) {
		return error('${key} must be a finite number')
	}
	f := f32(v.f64())
	if math.is_nan(f64(f)) || math.is_inf(f64(f), 0) {
		return error('${key} must be finite')
	}
	return f
}

pub fn parse_opt_int(m map[string]json2.Any, key string, fallback int) !int {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if !infra.json_is_numeric(v) {
		return error('${key} must be an integer')
	}
	return v.int()
}

pub fn parse_opt_bool(m map[string]json2.Any, key string, fallback bool) !bool {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if v !is bool {
		return error('${key} must be a boolean')
	}
	return v.bool()
}

pub fn parse_cn_ramp_pair(m map[string]json2.Any) !(f32, f32) {
	ramp_in := parse_opt_f32(m, 'ramp_in', f32(0.0))!
	ramp_out := parse_opt_f32(m, 'ramp_out', f32(0.0))!
	if ramp_in < 0.0 || ramp_in > 1.0 || ramp_out < 0.0 || ramp_out > 1.0 {
		return error('controlnet ramp_in/ramp_out must be finite in [0.0, 1.0]')
	}
	return ramp_in, ramp_out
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

pub fn parse_color4_any(any json2.Any, fallback [4]f32) ![4]f32 {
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
			if !infra.json_is_numeric(arr[i]) {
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

pub fn parse_flat_f32_array(any json2.Any) ![]f32 {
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
				if !infra.json_is_numeric(sub) {
					return error('expected numeric element in nested array')
				}
				fv := sub.f64()
				if math.is_nan(fv) || math.is_inf(fv, 0) {
					return error('expected finite numeric element in nested array')
				}
				out << f32(fv)
			}
		} else {
			if !infra.json_is_numeric(elem) {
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

pub fn find_canonical_server_op_numeric_params(op_name string) []string {
	norm := op_name.trim_space().to_lower()
	for spec in ops.canonical_image_op_schemas() {
		if spec.op == norm {
			return spec.numeric_params
		}
	}
	return []string{}
}

fn parse_liquify_stroke_kind(v json2.Any) !f32 {
	if infra.json_is_numeric(v) {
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
			if !infra.json_is_numeric(v) {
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

pub fn is_op_bool_flag_param(key string) bool {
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
		if infra.json_is_numeric(val) {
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
	} else if infra.json_is_numeric(val) {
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

pub fn parse_image_op_item(raw json2.Any, img_w int, img_h int) !ops.ImageOpItem {
	if raw !is map[string]json2.Any {
		return error('each op entry must be a JSON object')
	}
	m := raw.as_map()
	op_name := (m['op'] or { return error('op entry missing "op" field') }).str().trim_space()
	if op_name.len == 0 {
		return error('op entry has empty "op" field')
	}
	if !ops.is_canonical_server_op(op_name) {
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
			px_b := imaging.decode_bounded_image_b64(raw_mb, 'mask_b')!
			if px_b.width != img_w || px_b.height != img_h {
				return error('mask_b dimensions ${px_b.width}x${px_b.height} != image ${img_w}x${img_h}')
			}
			imaging.to_rgba_u8(px_b)!
		} else {
			imaging.decode_selection_mask_b64(raw_mb, img_w, img_h)!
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
	return ops.ImageOpItem{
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

pub fn parse_json_controlnet_units(any json2.Any) ![]core.ControlNetUnit {
	if any !is []json2.Any {
		return error('controlnets must be a JSON array')
	}
	mut out := []core.ControlNetUnit{}
	for item in any.as_array() {
		if item !is map[string]json2.Any {
			return error('each controlnet entry must be an object')
		}
		m := item.as_map()
		enabled := parse_opt_bool(m, 'enabled', true)!
		model := if v := m['model'] {
			v.str()
		} else if !enabled {
			''
		} else {
			return error('controlnet entry missing model')
		}
		img_b64 := if v := m['image_b64'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := m['image'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := m['input_image'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}
		pre_str := if v := m['preprocessor'] {
			if v is json2.Null { 'none' } else { v.str() }
		} else if v := m['module'] {
			if v is json2.Null { 'none' } else { v.str() }
		} else {
			'none'
		}
		pre := core.parse_preprocessor_kind(pre_str)!
		mode_str := if v := m['control_mode'] {
			if v is json2.Null { 'balanced' } else { v.str() }
		} else {
			'balanced'
		}
		cmode := core.parse_control_mode(mode_str)!
		rmode_str := if v := m['resize_mode'] {
			if v is json2.Null { 'crop' } else { v.str() }
		} else {
			'crop'
		}
		rmode := core.parse_control_resize_mode(rmode_str)!
		curve_str := if v := m['timestep_curve'] {
			if v is json2.Null { '' } else { v.str() }
		} else { '' }
		tcurve := core.parse_control_timestep_curve(curve_str)!
		union_mode := (if v := m['union_mode'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := m['control_type'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}).trim_space().to_lower()
		def_w, def_gs, def_ge := if union_mode.len > 0 {
			core.default_union_cn_preset(union_mode)
		} else {
			f32(1.0), f32(0.0), f32(1.0)
		}
		pre_low := parse_opt_f32(m, 'preprocessor_low', f32(0.0))!
		pre_high := parse_opt_f32(m, 'preprocessor_high', f32(0.0))!
		low_t := parse_opt_f32(m, 'low_thresh', f32(0.1))!
		high_t := parse_opt_f32(m, 'high_thresh', f32(0.25))!
		cn_weight := parse_opt_f32(m, 'weight', def_w)!
		if cn_weight < 0.0 || cn_weight > 4.0 {
			return error('controlnet weight must be finite in [0.0, 4.0]')
		}
		cn_start := parse_opt_f32(m, 'guidance_start', def_gs)!
		cn_end := parse_opt_f32(m, 'guidance_end', def_ge)!
		if cn_start < 0.0 || cn_end > 1.0 || cn_start > cn_end {
			return error('controlnet guidance range must satisfy 0.0 <= guidance_start <= guidance_end <= 1.0')
		}
		cn_thr := parse_opt_int(m, 'threshold', 128)!
		if cn_thr < 0 || cn_thr > 255 {
			return error('controlnet threshold must be in [0, 255]')
		}
		cn_dilate := parse_opt_int(m, 'dilate_radius', 1)!
		if cn_dilate < 0 || cn_dilate > 32 {
			return error('controlnet dilate_radius must be in [0, 32]')
		}
		cn_blur := parse_opt_int(m, 'blur_radius', 2)!
		if cn_blur < 0 || cn_blur > 64 {
			return error('controlnet blur_radius must be in [0, 64]')
		}
		if math.is_nan(f64(low_t)) || math.is_inf(f64(low_t), 0) || low_t < 0.0 || low_t > 1.0
			|| math.is_nan(f64(high_t)) || math.is_inf(f64(high_t), 0) || high_t < 0.0 || high_t > 1.0
			|| low_t > high_t {
			return error('controlnet low_thresh/high_thresh must be finite with 0.0 <= low_thresh <= high_thresh <= 1.0')
		}
		if math.is_nan(f64(pre_low)) || math.is_inf(f64(pre_low), 0) || pre_low < 0.0 || pre_low > 255.0
			|| math.is_nan(f64(pre_high)) || math.is_inf(f64(pre_high), 0) || pre_high < 0.0 || pre_high > 255.0
			|| pre_low > pre_high {
			return error('controlnet preprocessor_low/preprocessor_high must be finite in [0.0, 255.0]')
		}
		cn_ramp_in, cn_ramp_out := parse_cn_ramp_pair(m)!
		out << core.ControlNetUnit{
			model:             model
			image_b64:         img_b64
			enabled:           enabled
			preprocessor:      pre
			weight:            cn_weight
			guidance_start:    cn_start
			guidance_end:      cn_end
			control_mode:      cmode
			union_mode:        union_mode
			resize_mode:       rmode
			threshold:         u8(cn_thr)
			invert:            parse_opt_bool(m, 'invert', false)!
			dilate_radius:     cn_dilate
			low_thresh:        low_t
			high_thresh:       high_t
			blur_radius:       cn_blur
			preprocessor_low:  pre_low
			preprocessor_high: pre_high
			pixel_perfect:     parse_opt_bool(m, 'pixel_perfect', false)!
			timestep_curve:    tcurve
			ramp_in:           cn_ramp_in
			ramp_out:          cn_ramp_out
		}
	}
	return out
}
