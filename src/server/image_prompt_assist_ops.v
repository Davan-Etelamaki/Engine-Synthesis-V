// Stateful editor operation protocol (stack/sel/tone/fx/style/xform/draw)
// and live layer-stack prompt summary for AI Edit plan_edit and review_edit.
// Strictly validates op names against the Tier-1 allowlist, clamps coordinates
// and numeric bounds, sanitizes layer IDs/$last aliases, and rejects unknown ops.
module server

import json2
import math
import strings

const prompt_assist_max_editor_ops = 16
const prompt_assist_max_stack_layers_summary = 32
const prompt_assist_max_op_depth = 4
const prompt_assist_max_op_array_len = 64

const prompt_assist_editor_op_allowlist = [
	'stack.create',
	'stack.update',
	'stack.delete',
	'stack.reorder',
	'stack.duplicate',
	'stack.merge',
	'stack.clip_mask',
	'stack.mask_attach',
	'sel.shape',
	'sel.wand',
	'sel.color_range',
	'sel.subject',
	'sel.modify',
	'sel.bool',
	'tone.levels',
	'tone.curves',
	'tone.balance',
	'tone.white_balance',
	'tone.hsl',
	'tone.shadow_highlight',
	'tone.colorize',
	'tone.gradient_map',
	'tone.quantize',
	'tone.desaturate',
	'tone.auto_balance',
	'fx.sharpen',
	'fx.blur',
	'fx.vignette',
	'fx.grain',
	'fx.pixelate',
	'style.set',
	'style.clear',
	'xform.crop',
	'xform.basic',
	'xform.perspective',
	'xform.liquify',
	'draw.fill',
	'draw.gradient',
	'draw.stroke',
	'draw.clone',
	'draw.heal',
	'draw.dodge_burn',
	'draw.text',
]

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
	eprintln('[prompt-assist] editor_op_target_dropped raw=${sanitize_diag_snippet(raw)}')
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
	if k in ['x', 'y', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'rx', 'ry', 'w', 'h', 'src_x', 'src_y',
		'dst_x', 'dst_y', 'anchor_x', 'anchor_y', 'from_x', 'from_y', 'to_x', 'to_y', 'black',
		'white', 'in_black', 'in_white', 'out_black', 'out_white'] {
		return clamp_f64(val, 0.0, 1.0)
	}
	if k in ['opacity', 'opac', 'strength', 'hardness', 'tolerance', 'tol', 'threshold', 'grayscale',
		'invert', 'pos', 't'] {
		return clamp_f64(val, 0.0, 1.0)
	}
	if k == 'amount' {
		return clamp_f64(val, 0.0, 4.0)
	}
	if k in ['gamma'] {
		return clamp_f64(val, 0.1, 10.0)
	}
	if k in ['hue', 'hue_deg'] {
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
		'yellow_blue'] {
		return clamp_f64(val, -1.0, 1.0)
	}
	if k in ['offset_x', 'offset_y', 'dx', 'dy'] {
		if op_name == 'style.set' {
			return clamp_f64(val, -256.0, 256.0)
		}
		return clamp_f64(val, -1.0, 1.0)
	}
	if k in ['feather', 'radius', 'blur', 'blur_px', 'size', 'stroke_width', 'expand', 'contract',
		'grow', 'shrink', 'block_size'] {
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
		if kl in ['color', 'fill', 'stroke', 'color_a', 'color_b', 'from_color', 'to_color',
			'tint_color', 'shadow_color'] {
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
			eprintln('[prompt-assist] editor_op_dropped reason=not_array raw=${sanitize_diag_snippet(raw.str())}')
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
			eprintln('[prompt-assist] editor_op_dropped reason=not_object raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		im := item.as_map()
		op_name := if ov := im['op'] {
			if ov !is json2.Null { ov.str().trim_space().to_lower() } else { '' }
		} else {
			''
		}
		if op_name !in prompt_assist_editor_op_allowlist {
			eprintln('[prompt-assist] editor_op_dropped reason=unknown_op op=${sanitize_diag_snippet(op_name)}')
			continue
		}
		mut target := ''
		if tv := im['target'] {
			if tv !is json2.Null {
				target = sanitize_editor_op_target(tv.str())
			}
		}
		mut args_pairs := []string{}
		if av := im['args'] {
			if av is map[string]json2.Any {
				for ak, aval in av.as_map() {
					ck := sanitize_editor_op_key(ak)
					if ck.len == 0 {
						continue
					}
					if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
						args_pairs << '${jstr(ck)}:${enc}'
					}
				}
			}
		} else {
			for ak, aval in im {
				if ak in ['op', 'target'] {
					continue
				}
				ck := sanitize_editor_op_key(ak)
				if ck.len == 0 {
					continue
				}
				if enc := sanitize_editor_op_value(op_name, ck, aval, 1) {
					args_pairs << '${jstr(ck)}:${enc}'
				}
			}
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

fn format_bbox_short(any json2.Any) string {
	if any !is []json2.Any {
		return ''
	}
	arr := any.as_array()
	if arr.len != 4 {
		return ''
	}
	mut parts := []string{cap: 4}
	for v in arr {
		if !json_is_numeric(v) {
			return ''
		}
		parts << '${clamp_f64(v.f64(), 0.0, 1.0):.2f}'
	}
	return '[${parts.join(',')}]'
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
	if cv := sm['canvas'] {
		if cv is map[string]json2.Any {
			cm := cv.as_map()
			cw := if v := cm['w'] { clamp_int(v.int(), 0, 16384) } else { 0 }
			ch := if v := cm['h'] { clamp_int(v.int(), 0, 16384) } else { 0 }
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
			bb := if v := selm['bbox'] { format_bbox_short(v) } else { '' }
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
				bb := if v := lm['bbox'] { format_bbox_short(v) } else { '' }
				bb_s := if bb.len > 0 { ' bbox=${bb}' } else { '' }
				sb.write_string('- ${id} [${kind}] "${name}" vis=${vis} opac=${opac:.2f} blend=${blend}${flags}${bb_s}\n')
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

fn prompt_assist_editor_ops_rules() string {
	return 'TOOL DECISION RULE (MANDATORY): Even when the user does not mention editing tools, whenever the request involves color/tone/lighting grading (levels, curves, white_balance, balance, hsl, shadow_highlight, colorize, gradient_map, desaturate, auto_balance), filters/styles (sharpen, blur, vignette, grain, pixelate, drop_shadow, outer_glow, stroke), subject/background cutout (sel.subject, sel.wand, sel.color_range, sel.modify), geometry/warp (crop, basic, perspective, liquify), or paint/retouch/text (fill, gradient, stroke, clone, heal, dodge_burn, text): YOU MUST populate "editor_ops":[...] using exact op names from the catalog! If the entire request can be fulfilled deterministically with editor_ops (no new objects/faces/scenes need to be generated), SET "skip_diffusion":true and "edit_mode":"composite" so the GPU pixel engine executes it cleanly in milliseconds and you inspect the result on the next review pass. Only use diffusion ("skip_diffusion":false) when generating/redrawing visual content; on hybrid edits (partly generative + partly lighting/color/text/compositing), pair "editor_ops" with diffusion ("regions"/"mask_shapes" + "suggested_controlnet") in the same turn or as a follow-up step. Always inspect "LIVE LAYER STACK:" above and target existing layer IDs (L0, L1, ...) directly via stack.update/stack.delete/stack.reorder/tone.*/fx.*/style.set instead of recreating layers. ' +
		'STATEFUL EDITOR OPS ("editor_ops", max 16/turn, target=L0..Ln or "\$last", all coords normalized [0..1]; set "skip_diffusion":true for deterministic editor turns reviewed on the next pass): ' +
		'stack.create{kind,name,opac,blend,ref}, stack.update{opac,blend,vis,name}, stack.delete, stack.reorder{to_index}, stack.duplicate, stack.merge{with}, stack.clip_mask{on}, stack.mask_attach{invert,feather}; ' +
		'sel.shape{type,x1,y1,x2,y2,cx,cy,rx,ry,points}, sel.wand{x,y,tolerance,contiguous}, sel.color_range{color,tolerance}, sel.subject{}, sel.modify{feather,expand,contract,invert}, sel.bool{mode}; ' +
		'tone.levels{in_black,gamma,in_white,out_black,out_white}, tone.curves{points}, tone.balance{shadows,midtones,highlights}, tone.white_balance{temperature,tint}, tone.hsl{hue_deg,saturation,brightness}, tone.shadow_highlight{shadows,highlights}, tone.colorize{color,amount}, tone.gradient_map{color_a,color_b}, tone.quantize{levels_count}, tone.desaturate{amount}, tone.auto_balance{}; ' +
		'fx.sharpen{amount,radius}, fx.blur{radius}, fx.vignette{amount,radius}, fx.grain{amount}, fx.pixelate{block_size}; ' +
		'style.set{styles}, style.clear{}; ' +
		'xform.crop{x1,y1,x2,y2}, xform.basic{scale_x,scale_y,rotate_deg,flip_h,flip_v,offset_x,offset_y}, xform.perspective{corners}, xform.liquify{from_x,from_y,to_x,to_y,radius,strength}; ' +
		'draw.fill{color,opacity}, draw.gradient{from_color,to_color,from_x,from_y,to_x,to_y}, draw.stroke{points,color,stroke_width}, draw.clone{src_x,src_y,dst_x,dst_y,radius}, draw.heal{x,y,radius}, draw.dodge_burn{x,y,radius,strength}, draw.text{text,x,y,color,font_size}. ' +
		'EXAMPLES: {"editor_ops":[{"op":"sel.subject","kind":"foreground"},{"op":"stack.mask_attach","target":"L0","source":"from_selection"},{"op":"tone.white_balance","target":"L0","temp":0.25,"vibrance":0.2},{"op":"fx.vignette","target":"L0","amount":0.35},{"op":"style.set","target":"L0","mode":"drop_shadow","offset_x":8,"offset_y":10,"radius":14}],"skip_diffusion":true} | {"editor_ops":[{"op":"xform.crop","x":0.05,"y":0.05,"w":0.9,"h":0.9},{"op":"fx.sharpen","target":"L0","amount":1.4,"radius":1.5},{"op":"draw.text","text":"TITLE","x":0.1,"y":0.08,"color":"#ffffff","font_size":48}],"skip_diffusion":true}. '
}
