// Stateful editor operation protocol (stack/sel/tone/fx/style/xform/draw)
// and live layer-stack prompt summary for AI Edit plan_edit and review_edit.
// Strictly validates op names against the Tier-1 allowlist, clamps coordinates
// and numeric bounds, sanitizes layer IDs/$last aliases, and rejects unknown ops.
module server

import diffusion
import json2
import math
import strings

const prompt_assist_max_editor_ops = 16
const prompt_assist_max_stack_layers_summary = 32
const prompt_assist_max_op_depth = 4
const prompt_assist_max_op_array_len = 64

struct PromptAssistEditorOp {
	op        string
	target    string
	args_json string
}

fn sanitize_editor_op_target(raw string) string {
	t := raw.trim_space()
	if t.len == 0 {
		return ''
	}
	low := t.to_lower()
	if low in ['\$last', 'all', 'canvas', 'base', 'active'] {
		return low
	}
	if low.len >= 2 && low[0] == `l` && low.len <= 4 {
		mut digits_ok := true
		for ch in low[1..].bytes() {
			if ch < `0` || ch > `9` {
				digits_ok = false
				break
			}
		}
		if digits_ok {
			return 'L${low[1..]}'
		}
	}
	eprintln('[prompt-assist] editor_op_target_dropped field=target len=${raw.len}')
	return ''
}

fn sanitize_editor_op_key(raw string) string {
	mut out := []u8{cap: 40}
	for ch in raw.trim_space().bytes() {
		if out.len >= 40 {
			break
		}
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` {
			out << ch
		}
	}
	return out.bytestr()
}

fn clamp_editor_op_number(op_name string, key string, val f64) f64 {
	if math.is_nan(val) || math.is_inf(val, 0) {
		return 0.0
	}
	k := key.to_lower()
	if k in ['x', 'y', 'x0', 'y0', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'w', 'h',
		'src_x', 'src_y', 'dst_x', 'dst_y', 'anchor_x', 'anchor_y', 'from_x', 'from_y', 'to_x',
		'to_y', 'black', 'white', 'in_black', 'in_white', 'out_black', 'out_white'] {
		return clamp_f64(val, 0.0, 1.0)
	}
	if k in ['rx', 'ry'] {
		return clamp_f64(val, 0.0, 0.5)
	}
	if k in ['opacity', 'opac', 'hardness', 'grayscale', 'invert', 'pos', 't'] {
		return clamp_f64(val, 0.0, 1.0)
	}
	if k == 'strength' {
		if op_name == 'xform.liquify' {
			return clamp_f64(val, -2.0, 2.0)
		}
		return clamp_f64(val, 0.0, 1.0)
	}
	if k in ['tolerance', 'tol', 'threshold'] {
		return clamp_f64(val, 0.0, 255.0)
	}
	if k == 'px' {
		return clamp_f64(val, 0.0, 64.0)
	}
	if k == 'amount' {
		if op_name == 'fx.sharpen' {
			return clamp_f64(val, 0.0, 5.0)
		}
		return clamp_f64(val, 0.0, 4.0)
	}
	if k in ['gamma'] {
		return clamp_f64(val, 0.1, 10.0)
	}
	if k in ['hue', 'hue_deg'] {
		if op_name == 'tone.colorize' {
			return clamp_f64(val, 0.0, 360.0)
		}
		return clamp_f64(val, -180.0, 180.0)
	}
	if k in ['rotate', 'rotate_deg', 'angle'] {
		return clamp_f64(val, -360.0, 360.0)
	}
	if k in ['scale', 'scale_x', 'scale_y'] {
		return clamp_f64(val, 0.05, 8.0)
	}
	if k in ['exposure'] {
		return clamp_f64(val, -4.0, 4.0)
	}
	if k in ['temperature', 'temp', 'tint', 'brightness', 'light', 'lightness', 'contrast', 'saturation',
		'sat', 'shadows', 'highlights', 'midtones', 'vibrance', 'cyan_red', 'magenta_green',
		'yellow_blue', 'shadows_r', 'shadows_g', 'shadows_b', 'midtones_r', 'midtones_g',
		'midtones_b', 'highlights_r', 'highlights_g', 'highlights_b'] {
		return clamp_f64(val, -1.0, 1.0)
	}
	if k in ['offset_x', 'offset_y', 'tx', 'ty', 'dx', 'dy'] {
		if op_name == 'style.set' {
			return clamp_f64(val, -256.0, 256.0)
		}
		return clamp_f64(val, -1.0, 1.0)
	}
	if k in ['feather', 'radius', 'blur', 'blur_px', 'size', 'cell_size', 'stroke_width', 'expand',
		'contract', 'grow', 'shrink', 'block_size'] {
		return clamp_f64(val, -256.0, 256.0)
	}
	if k in ['font_size'] {
		return clamp_f64(val, 6.0, 256.0)
	}
	if k in ['index', 'z_index', 'to_index', 'levels', 'levels_count', 'colors', 'steps'] {
		return clamp_f64(val, -100.0, 256.0)
	}
	return clamp_f64(val, -4096.0, 4096.0)
}

fn sanitize_editor_op_kind_ident(raw string) string {
	mut out := []u8{cap: 32}
	for ch in raw.trim_space().to_lower().bytes() {
		if out.len >= 32 {
			break
		}
		if (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) || ch == `_` || ch == `-` {
			out << ch
		}
	}
	return out.bytestr()
}

fn sanitize_editor_op_value(op_name string, key string, val json2.Any, depth int) ?string {
	if depth > prompt_assist_max_op_depth {
		return none
	}
	kl := key.to_lower()
	if val is json2.Null {
		return 'null'
	}
	if val is bool {
		return if val { 'true' } else { 'false' }
	}
	if json_is_numeric(val) {
		c := clamp_editor_op_number(op_name, kl, val.f64())
		if val is i64 || val is int || math.floor(c) == c {
			return '${int(c)}'
		}
		return '${c:.4f}'
	}
	if val is string {
		if kl in ['color', 'color2', 'fill', 'stroke', 'color_a', 'color_b', 'from_color',
			'to_color', 'tint_color', 'shadow_color'] {
			col := validate_prompt_assist_css_color(val)
			return if col.len > 0 { jstr(col) } else { none }
		}
		if kl in ['blend', 'blend_mode'] {
			return jstr(normalize_prompt_assist_blend_mode(val))
		}
		if kl == 'kind' {
			if op_name.starts_with('stack.') {
				return jstr(normalize_prompt_assist_layer_kind(val))
			}
			ident := sanitize_editor_op_kind_ident(val)
			return if ident.len > 0 { jstr(ident) } else { none }
		}
		if kl in ['target', 'layer', 'src_layer', 'mask_layer', 'other', 'id'] {
			tid := sanitize_editor_op_target(val)
			return if tid.len > 0 { jstr(tid) } else { none }
		}
		if kl == 'ref' {
			rn := normalize_prompt_assist_source_id(val)
			return if rn.len > 0 { jstr(rn) } else { none }
		}
		if kl == 'name' {
			return jstr(sanitize_prompt_assist_layer_name(val))
		}
		if kl == 'd' {
			return jstr(sanitize_prompt_assist_path_d(val))
		}
		if op_name == 'svg' && kl in ['svg', 'svg_markup'] {
			san_svg := sanitize_prompt_assist_svg(val) or {
				eprintln('[prompt-assist] editor_op_svg_rejected field=svg err_len=${err.msg().len}')
				return none
			}
			return jstr(san_svg)
		}
		return jstr(utf8_truncate_bytes(val.trim_space(), 256))
	}
	if val is []json2.Any {
		mut elems := []string{}
		for i, item in val.as_array() {
			if i >= prompt_assist_max_op_array_len {
				break
			}
			if enc := sanitize_editor_op_value(op_name, kl, item, depth + 1) {
				elems << enc
			}
		}
		return '[${elems.join(',')}]'
	}
	if val is map[string]json2.Any {
		mut pairs := []string{}
		for mk, mv in val.as_map() {
			ck := sanitize_editor_op_key(mk)
			if ck.len == 0 {
				continue
			}
			if enc := sanitize_editor_op_value(op_name, ck, mv, depth + 1) {
				pairs << '${jstr(ck)}:${enc}'
			}
		}
		return '{${pairs.join(',')}}'
	}
	return none
}

fn parse_raw_editor_ops(raw json2.Any) []PromptAssistEditorOp {
	if raw !is []json2.Any {
		if raw !is json2.Null {
			eprintln('[prompt-assist] editor_op_dropped reason=not_array len=${raw.str().len}')
		}
		return []PromptAssistEditorOp{}
	}
	mut out := []PromptAssistEditorOp{}
	arr := raw.as_array()
	for i, item in arr {
		if out.len >= prompt_assist_max_editor_ops {
			eprintln('[prompt-assist] editor_op_dropped reason=cap_exceeded remaining=${arr.len - i}')
			break
		}
		if item !is map[string]json2.Any {
			eprintln('[prompt-assist] editor_op_dropped reason=not_object len=${item.str().len}')
			continue
		}
		im := item.as_map()
		op_name := if ov := im['op'] {
			if ov !is json2.Null { ov.str().trim_space().to_lower() } else { '' }
		} else {
			''
		}
		if !diffusion.is_canonical_editor_op(op_name) {
			eprintln('[prompt-assist] editor_op_dropped reason=unknown_op field=op len=${op_name.len}')
			continue
		}
		mut target := ''
		if tv := im['target'] {
			if tv !is json2.Null {
				target = sanitize_editor_op_target(tv.str())
			}
		}
		mut args_pairs := []string{}
		mut seen_keys := map[string]bool{}
		mut svg_ok := false
		mut svg_failed := false
		has_params := 'params' in im
		has_args := 'args' in im
		if has_params {
			pv := im['params'] or { json2.Any(json2.Null{}) }
			if pv !is map[string]json2.Any {
				eprintln('[prompt-assist] editor_op_dropped reason=params_not_object op=${op_name}')
				continue
			}
			for ak, aval in pv.as_map() {
				ck := sanitize_editor_op_key(ak)
				if ck.len == 0 || ck in seen_keys {
					continue
				}
				seen_keys[ck] = true
				if op_name == 'svg' && ck.to_lower() in ['svg', 'svg_markup'] {
					if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
						args_pairs << '${jstr(ck)}:${enc}'
						svg_ok = true
					} else {
						svg_failed = true
					}
					continue
				}
				if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
					args_pairs << '${jstr(ck)}:${enc}'
				}
			}
		}
		if has_args {
			av := im['args'] or { json2.Any(json2.Null{}) }
			if av !is map[string]json2.Any {
				eprintln('[prompt-assist] editor_op_dropped reason=args_not_object op=${op_name}')
				continue
			}
			for ak, aval in av.as_map() {
				ck := sanitize_editor_op_key(ak)
				if ck.len == 0 || ck in seen_keys {
					continue
				}
				seen_keys[ck] = true
				if op_name == 'svg' && ck.to_lower() in ['svg', 'svg_markup'] {
					if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
						args_pairs << '${jstr(ck)}:${enc}'
						svg_ok = true
					} else {
						svg_failed = true
					}
					continue
				}
				if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
					args_pairs << '${jstr(ck)}:${enc}'
				}
			}
		}
		for ak, aval in im {
			if ak in ['op', 'target', 'params', 'args'] {
				continue
			}
			ck := sanitize_editor_op_key(ak)
			if ck.len == 0 || ck in seen_keys {
				continue
			}
			seen_keys[ck] = true
			if op_name == 'svg' && ck.to_lower() in ['svg', 'svg_markup'] {
				if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
					args_pairs << '${jstr(ck)}:${enc}'
					svg_ok = true
				} else {
					svg_failed = true
				}
				continue
			}
			if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
				args_pairs << '${jstr(ck)}:${enc}'
			}
		}
		if op_name == 'svg' && (svg_failed || !svg_ok) {
			eprintln('[prompt-assist] editor_op_dropped reason=invalid_svg op=svg')
			continue
		}
		out << PromptAssistEditorOp{
			op:        op_name
			target:    target
			args_json: '{${args_pairs.join(',')}}'
		}
	}
	return out
}

fn parse_editor_ops_from_map(dm map[string]json2.Any) []PromptAssistEditorOp {
	if ev := dm['editor_ops'] {
		return parse_raw_editor_ops(ev)
	}
	if ov := dm['ops'] {
		return parse_raw_editor_ops(ov)
	}
	return []PromptAssistEditorOp{}
}

fn format_editor_ops_json(ops []PromptAssistEditorOp) string {
	mut items := []string{cap: ops.len}
	for op in ops {
		tgt := if op.target.len > 0 { ',"target":${jstr(op.target)}' } else { '' }
		items << '{"op":${jstr(op.op)}${tgt},"args":${op.args_json}}'
	}
	return items.join(',')
}

fn editor_ops_has_sel(ops []PromptAssistEditorOp) bool {
	for eo in ops {
		if eo.op.starts_with('sel.') {
			return true
		}
	}
	return false
}

fn format_bbox_short(any json2.Any, cw int, ch int) string {
	if any !is []json2.Any {
		return ''
	}
	arr := any.as_array()
	if arr.len != 4 {
		return ''
	}
	mut vals := [4]f64{}
	mut has_px := false
	for i, v in arr {
		if !json_is_numeric(v) {
			return ''
		}
		fv := v.f64()
		if math.is_nan(fv) || math.is_inf(fv, 0) {
			return ''
		}
		vals[i] = fv
		if fv > 1.0 {
			has_px = true
		}
	}
	if has_px {
		if cw <= 0 || ch <= 0 {
			return ''
		}
		fw := f64(cw)
		fh := f64(ch)
		x1 := clamp_f64(vals[0] / fw, 0.0, 1.0)
		y1 := clamp_f64(vals[1] / fh, 0.0, 1.0)
		x2 := clamp_f64((vals[0] + vals[2]) / fw, 0.0, 1.0)
		y2 := clamp_f64((vals[1] + vals[3]) / fh, 0.0, 1.0)
		return '[${x1:.2f},${y1:.2f},${x2:.2f},${y2:.2f}]'
	}
	return '[${clamp_f64(vals[0], 0.0, 1.0):.2f},${clamp_f64(vals[1], 0.0, 1.0):.2f},${clamp_f64(vals[2], 0.0, 1.0):.2f},${clamp_f64(vals[3], 0.0, 1.0):.2f}]'
}

fn parse_prompt_assist_layer_stack(raw json2.Any) string {
	if raw is json2.Null {
		return ''
	}
	if raw !is map[string]json2.Any {
		eprintln('[prompt-assist] layer_stack_dropped reason=not_object')
		return ''
	}
	sm := raw.as_map()
	mut sb := strings.new_builder(256)
	sb.write_string('LIVE LAYER STACK:\n')
	mut cw := 0
	mut ch := 0
	if cv := sm['canvas'] {
		if cv is map[string]json2.Any {
			cm := cv.as_map()
			cw = if v := cm['w'] { clamp_int(v.int(), 0, 16384) } else { 0 }
			ch = if v := cm['h'] { clamp_int(v.int(), 0, 16384) } else { 0 }
			ct := if v := cm['turn'] { clamp_int(v.int(), 0, 1000) } else { 0 }
			sb.write_string('Canvas: ${cw}x${ch} turn=${ct}\n')
		}
	}
	if sv := sm['selection'] {
		if sv is map[string]json2.Any {
			selm := sv.as_map()
			active := if v := selm['active'] {
				p, _ := parse_bool_lenient(v, false)
				p
			} else {
				false
			}
			cov := if v := selm['coverage'] {
				clamp_f64(pa_finite_f64(v, 0.0), 0.0, 1.0)
			} else {
				0.0
			}
			bb := if v := selm['bbox'] { format_bbox_short(v, cw, ch) } else { '' }
			bb_s := if bb.len > 0 { ' bbox=${bb}' } else { '' }
			sb.write_string('Selection: active=${active} cov=${cov:.2f}${bb_s}\n')
		}
	}
	if lv := sm['layers'] {
		if lv is []json2.Any {
			sb.write_string('Layers:\n')
			for i, item in lv.as_array() {
				if i >= prompt_assist_max_stack_layers_summary {
					break
				}
				if item !is map[string]json2.Any {
					continue
				}
				lm := item.as_map()
				id := if v := lm['id'] { sanitize_editor_op_target(v.str()) } else { 'L${i}' }
				kind := if v := lm['kind'] {
					normalize_prompt_assist_layer_kind(v.str())
				} else {
					'image'
				}
				name := if v := lm['name'] {
					sanitize_prompt_assist_layer_name(v.str())
				} else {
					''
				}
				vis := if v := lm['vis'] {
					p, _ := parse_bool_lenient(v, true)
					if p { 1 } else { 0 }
				} else {
					1
				}
				opac := if v := lm['opac'] {
					clamp_f64(pa_finite_f64(v, 1.0), 0.0, 1.0)
				} else {
					1.0
				}
				blend := if v := lm['blend'] {
					normalize_prompt_assist_blend_mode(v.str())
				} else {
					'normal'
				}
				mut flags := ''
				if v := lm['clip'] {
					p, _ := parse_bool_lenient(v, false)
					if p {
						flags += ' clip'
					}
				}
				if v := lm['mask'] {
					p, _ := parse_bool_lenient(v, false)
					if p {
						flags += ' mask'
					}
				}
				if v := lm['styles'] {
					if v is []json2.Any && v.as_array().len > 0 {
						flags += ' styles=${v.as_array().len}'
					}
				}
				bb := if v := lm['bbox'] { format_bbox_short(v, cw, ch) } else { '' }
				bb_s := if bb.len > 0 { ' bbox=${bb}' } else { '' }
				role := infer_agent_layer_role(ImageAgentClientLayer{
					id:           id
					name:         name
					kind:         kind
					is_base:      i == 0
					is_base_mask: kind == 'mask'
				}, cw, ch)
				sb.write_string('- ${id} [${kind}] "${name}" vis=${vis} opac=${opac:.2f} blend=${blend}${flags}${bb_s} role=${role.str()}\n')
			}
		}
	}
	return utf8_truncate_bytes(sb.str(), 1200)
}

fn parse_layer_stack_from_map(m map[string]json2.Any) string {
	if lv := m['layer_stack'] {
		return parse_prompt_assist_layer_stack(lv)
	}
	return ''
}

fn unwrap_json_envelope(raw string) string {
	s := raw.trim_space()
	if !s.starts_with('{') {
		return s
	}
	if v := extract_json_string_field(s, 'prompt') {
		return v
	}
	if v := extract_json_string_field(s, 'negative_prompt') {
		return v
	}
	return ''
}

fn validate_prompt_assist_path(raw_path string) !string {
	mut path := raw_path
	if hash_idx := path.index('#') {
		path = path[..hash_idx]
	}
	if path.len == 0 || path == '/' {
		return '/v1/chat/completions'
	}
	if !path.starts_with('/') {
		path = '/' + path
	}
	if path.contains('\\') || has_unsafe_header_or_uri_bytes(path) {
		return error('prompt-assist URL path contains invalid characters')
	}
	path_only := path.all_before('?')
	lower_path := path_only.to_lower()
	if lower_path.contains('%2e%2e') || lower_path.contains('%2f') || lower_path.contains('%5c')
		|| lower_path.contains('%2e.') || lower_path.contains('.%2e') {
		return error('prompt-assist URL path must not contain percent-encoded traversal or separator sequences')
	}
	for seg in path_only.split('/') {
		if seg == '..' {
			return error('prompt-assist URL path must not contain .. traversal segments')
		}
	}
	return path
}

fn is_safe_upstream_err_token(s string) bool {
	if s.len < 1 || s.len > 64 {
		return false
	}
	for b in s.bytes() {
		if !((b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `_` || b == `.` || b == `-`) {
			return false
		}
	}
	return true
}

// extract_upstream_error_code returns a privacy-safe structured error.code (or error.type)
// token matching [a-zA-Z0-9_.-]{1,64} from a JSON upstream error response, or '' otherwise.
fn extract_upstream_error_code(body string) string {
	raw := json2.decode[json2.Any](body) or { return '' }
	if raw !is map[string]json2.Any {
		return ''
	}
	err_val := raw.as_map()['error'] or { return '' }
	if err_val !is map[string]json2.Any {
		return ''
	}
	err_obj := err_val.as_map()
	for k in ['code', 'type'] {
		v := err_obj[k] or { continue }
		if v !is string && !json_is_numeric(v) {
			continue
		}
		tok := v.str().trim_space()
		if is_safe_upstream_err_token(tok) {
			return tok
		}
	}
	return ''
}

fn prompt_assist_editor_ops_rules() string {
	return 'TOOL DECISION RULE (MANDATORY): Even when the user does not mention editing tools, whenever the request involves color/tone/lighting grading (levels, curves, white_balance, balance, hsl, shadow_highlight, colorize, gradient_map, quantize, desaturate, auto_balance), filters/styles (sharpen, blur, vignette, grain, pixelate, drop_shadow, outer_glow, stroke), subject/background cutout (sel.subject, sel.wand, sel.color_range, sel.modify), geometry/warp (crop, basic, perspective, liquify), or paint/retouch/text (fill, gradient, stroke, clone, heal, dodge_burn, text): YOU MUST populate "editor_ops":[...] using exact op names from the catalog! If the entire request can be fulfilled deterministically with editor_ops (no new objects/faces/scenes need to be generated), SET "skip_diffusion":true and "edit_mode":"composite" so the GPU pixel engine executes it cleanly in milliseconds and you inspect the result on the next review pass. Only use diffusion ("skip_diffusion":false) when generating/redrawing visual content; on hybrid edits (partly generative + partly lighting/color/text/compositing), pair "editor_ops" with diffusion ("regions"/"mask_shapes" + "suggested_controlnet") in the same turn or as a follow-up step. Always inspect "LIVE LAYER STACK:" above and target existing layer IDs (L0, L1, ...) directly via stack.update/stack.delete/stack.reorder/tone.*/fx.*/style.set instead of recreating layers. ' +
		'STATEFUL EDITOR OPS ("editor_ops", max 16/turn, target=L0..Ln or "\$last", all coords normalized [0..1]; top-level fields: op, target, mode/kind/action/type, color, color2, points, strokes, stops, curve_r, curve_g, curve_b, mask_b_b64, invert, contiguous, use_selection; numeric scalars go in "params" or top-level; colors are [r,g,b,a] 0..255 or "#RRGGBB"; set "skip_diffusion":true for deterministic editor turns reviewed on the next pass): ' +
		'stack.create{kind,name,opac,blend,ref}, stack.update{opac,blend,vis,name}, stack.delete, stack.reorder{to_index}, stack.duplicate, stack.merge{with}, stack.clip_mask{on}, stack.mask_attach{invert,feather}; ' +
		'sel.shape(mode=rect|ellipse|lasso,params:{x,y,w,h|cx,cy,rx,ry,feather},points:[x,y,...]) (for ellipse, rx/ry are half-width/half-height radii <=0.5, never diameters or x2/y2; use sel.shape mode="lasso" for stateful selection-driven inpaint or mask_shapes type="polygon" for direct mask polygons), sel.wand(params:{x,y,tolerance},contiguous), sel.color_range(color,invert,params:{tolerance,fuzziness}), sel.subject(params:{tolerance,feather}), sel.modify(mode=all|none|clear|invert|grow|shrink|feather|border,params:{radius}), sel.bool(mode=union|subtract|intersect,mask_b_b64); ' +
		'tone.levels(params:{in_black,in_white,gamma,out_black,out_white}), tone.curves(points,curve_r,curve_g,curve_b), tone.balance(params:{exposure,brightness,contrast,shadows_r,shadows_g,shadows_b,midtones_r,midtones_g,midtones_b,highlights_r,highlights_g,highlights_b}), tone.white_balance(params:{temp,tint}), tone.hsl(params:{vibrance,saturation,hue,lightness}), tone.shadow_highlight(params:{shadows,highlights}), tone.colorize(params:{hue,saturation,lightness}), tone.gradient_map(color,color2,stops), tone.quantize(params:{levels}), tone.desaturate(mode=luma|average|lightness), tone.auto_balance(); ' +
		'fx.sharpen(params:{radius,amount,threshold}), fx.blur(mode=gaussian|motion|surface,params:{radius,threshold,angle_deg}), fx.vignette(params:{amount,midpoint,feather},color2), fx.grain(params:{amount,monochrome,seed}), fx.pixelate(params:{cell_size}); ' +
		'style.set(mode=drop_shadow|outer_glow|stroke,color,params:{offset_x,offset_y,radius,opacity}); ' +
		'xform.crop(params:{x,y,w,h}), xform.basic(params:{scale_x,scale_y,rotate_deg,flip_h,flip_v,tx,ty,offset_x,offset_y,skew_x,skew_y}), xform.perspective(points:[x0,y0,x1,y1,x2,y2,x3,y3]), xform.liquify(mode=push|bloat|pinch|swirl,params:{cx,cy,dx,dy,radius:0.03..0.6 (fraction of min(w,h), not px),strength},strokes); ' +
		'draw.fill(mode=solid|flood,color,contiguous,params:{opacity,x,y,tolerance}), draw.gradient(mode=linear|radial|conic,color,color2,params:{x0,y0,x1,y1,opacity}), draw.stroke(mode=brush|eraser,color,points,params:{opacity,radius,hardness}), draw.clone(points,params:{src_x,src_y,opacity,radius,hardness}), draw.heal(points,params:{src_x,src_y,opacity,radius,hardness}), draw.dodge_burn(mode=dodge|burn,points,params:{exposure,strength,radius,hardness,range}), draw.text(text,color,params:{x,y,font_size}). ' +
		'EXAMPLES: {"editor_ops":[{"op":"sel.subject","kind":"foreground"},{"op":"stack.mask_attach","target":"L0","source":"from_selection"},{"op":"tone.white_balance","target":"L0","temp":0.25,"tint":0.05},{"op":"fx.vignette","target":"L0","amount":0.35},{"op":"style.set","target":"L0","mode":"drop_shadow","offset_x":8,"offset_y":10,"radius":14}],"skip_diffusion":true} | {"editor_ops":[{"op":"xform.crop","x":0.05,"y":0.05,"w":0.9,"h":0.9},{"op":"fx.sharpen","target":"L0","amount":1.4,"radius":1.5},{"op":"draw.text","text":"TITLE","x":0.1,"y":0.08,"color":"#ffffff","font_size":48}],"skip_diffusion":true} | {"edit_mode":"composite","editor_ops":[{"op":"tone.desaturate","target":"L0","mode":"luma"},{"op":"tone.levels","target":"L0","in_black":0.12,"in_white":0.82,"gamma":1.0},{"op":"fx.sharpen","target":"L0","amount":1.2,"radius":1.0}],"skip_diffusion":true} | {"edit_mode":"composite","editor_ops":[{"op":"xform.liquify","target":"L0","mode":"pinch","cx":0.5,"cy":0.22,"radius":0.22,"strength":0.35},{"op":"xform.liquify","target":"L0","mode":"push","cx":0.5,"cy":0.34,"dx":0.0,"dy":-0.04,"radius":0.16,"strength":0.5}],"skip_diffusion":true}. '
}
