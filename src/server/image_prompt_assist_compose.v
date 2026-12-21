// Compositional reference and part-preservation helpers for prompt-assist AI Edit.
// Sanitizes named reference identifiers, parses/validates client named_references,
// normalizes VLM base_image, save_references, and composite_ops plans, and guards
// against background-labeled regions paired with invert_mask=true.
module server

import json2
import math

const prompt_assist_max_named_refs = 12
const prompt_assist_max_ref_name_len = 48
const prompt_assist_max_save_refs = 4
const prompt_assist_max_workflow_steps = 12

struct PromptAssistWorkflowStep {
	step       int
	title      string
	goal       string
	edit_mode  string
	base_image string
	save_as    string
	status     string
}

struct PromptAssistNamedRef {
	name       string
	note       string
	has_region bool
	region     PromptAssistRegion
}

struct PromptAssistSaveRefOp {
	name       string
	source     string
	has_region bool
	region     PromptAssistRegion
	note       string
}

struct PromptAssistCompositeOp {
	ref_name       string
	has_src_region bool
	src_region     PromptAssistRegion
	has_dst_region bool
	dst_region     PromptAssistRegion
	feather        int
	opacity        f64
	protect        bool
	kind           string = 'ref'
	name           string
	visible        bool = true
	z_index        int
	blend_mode     string = 'normal'
	mask_shapes    []PromptAssistMaskShape
	mask_feather   int
	mask_invert    bool
	cutout_bg      bool
	transform      PromptAssistLayerTransform
	adjust         PromptAssistLayerAdjust
	shapes         []PromptAssistVectorShape
	svg            string
}

fn sanitize_prompt_assist_ref_name(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return ''
	}
	mut out := []u8{cap: prompt_assist_max_ref_name_len}
	for ch in trimmed.bytes() {
		if out.len >= prompt_assist_max_ref_name_len {
			break
		}
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-`
		if ok {
			out << ch
		}
	}
	return out.bytestr()
}

fn normalize_prompt_assist_source_id(raw string) string {
	low := raw.trim_space().to_lower()
	if low == 'original' || low == 'latest' {
		return low
	}
	return sanitize_prompt_assist_ref_name(raw)
}

fn parse_bool_lenient(v json2.Any, default_val bool) (bool, bool) {
	if v is bool {
		return v, false
	}
	if v is string {
		s := v.trim_space().to_lower()
		if s == 'true' {
			return true, false
		}
		if s == 'false' {
			return false, false
		}
	}
	return default_val, true
}

fn prompt_assist_image_label_for_ref(idx int, rev PromptAssistReviewCtx) string {
	if idx < rev.ref_labels.len && rev.ref_labels[idx].len > 0 {
		return rev.ref_labels[idx]
	}
	return 'ref_${idx + 1}'
}

fn build_prompt_assist_image_manifest(action string, img_b64 string, orig_img_b64 string, rev PromptAssistReviewCtx) string {
	mut lines := []string{}
	mut n := 0
	if img_b64.len > 0 {
		n++
		lbl := if action == 'review_edit' { 'latest edited / After' } else { 'source/original' }
		lines << '- Image ${n} (${lbl})'
	}
	if action == 'review_edit' && orig_img_b64.len > 0 {
		n++
		lines << '- Image ${n} (original source / Before)'
	}
	if rev.mask_b64.len > 0 {
		n++
		lines << '- Image ${n} (active inpaint mask — white=edit, black=keep)'
	}
	for idx, rb in rev.ref_b64s {
		if rb.len > 0 {
			n++
			lines << '- Image ${n} (${prompt_assist_image_label_for_ref(idx, rev)})'
		}
	}
	if lines.len == 0 {
		return ''
	}
	return 'Attached images:\n${lines.join('\n')}\n'
}

fn parse_prompt_assist_ref_images_dedup(raw json2.Any) !([]string, []string, []string) {
	if raw is json2.Null {
		return []string{}, []string{}, []string{}
	}
	if raw !is []json2.Any {
		return error('reference_images_b64 must be an array')
	}
	arr := raw.as_array()
	mut mimes := []string{}
	mut b64s := []string{}
	mut labels := []string{}
	mut idx_by_b64 := map[string]int{}
	for i, item in arr {
		if item !is string {
			return error('reference_images_b64 entries must be strings')
		}
		m, b := strip_and_validate_image_b64(item.str())!
		if b.len == 0 {
			continue
		}
		lbl := 'ref_${i + 1}'
		if existing_idx := idx_by_b64[b] {
			labels[existing_idx] = '${labels[existing_idx]}, ${lbl}'
			continue
		}
		if b64s.len >= prompt_assist_max_ref_images {
			return error('reference_images_b64 exceeds ${prompt_assist_max_ref_images} image limit')
		}
		idx_by_b64[b] = b64s.len
		mimes << m
		b64s << b
		labels << lbl
	}
	return mimes, b64s, labels
}

fn parse_prompt_assist_unit_box(raw_x1 f64, raw_y1 f64, raw_x2 f64, raw_y2 f64, label string, raw_src string) ?PromptAssistRegion {
	if math.is_nan(raw_x1) || math.is_nan(raw_y1) || math.is_nan(raw_x2) || math.is_nan(raw_y2)
		|| math.is_inf(raw_x1, 0) || math.is_inf(raw_y1, 0) || math.is_inf(raw_x2, 0)
		|| math.is_inf(raw_y2, 0) {
		eprintln('[prompt-assist] region_dropped reason=non_finite label=${label} raw=${sanitize_diag_snippet(raw_src)}')
		return none
	}
	if raw_x1 > 1.0 || raw_y1 > 1.0 || raw_x2 > 1.0 || raw_y2 > 1.0 {
		eprintln('[prompt-assist] region_dropped reason=pixel_coords_gt_1 label=${label} raw=${sanitize_diag_snippet(raw_src)}')
		return none
	}
	if raw_x1 < 0.0 || raw_y1 < 0.0 || raw_x2 < 0.0 || raw_y2 < 0.0 {
		eprintln('[prompt-assist] region_dropped reason=negative_coords label=${label} raw=${sanitize_diag_snippet(raw_src)}')
		return none
	}
	if raw_x2 <= raw_x1 || raw_y2 <= raw_y1 {
		eprintln('[prompt-assist] region_dropped reason=collapsed_box label=${label} raw=${sanitize_diag_snippet(raw_src)}')
		return none
	}
	return PromptAssistRegion{
		label: label
		x1:    raw_x1
		y1:    raw_y1
		x2:    raw_x2
		y2:    raw_y2
	}
}

fn parse_prompt_assist_region_any(any json2.Any, default_label string) ?PromptAssistRegion {
	if any is map[string]json2.Any {
		rm := any.as_map()
		lbl_raw := if v := rm['label'] {
			if v !is json2.Null { v.str().trim_space() } else { '' }
		} else {
			''
		}
		lbl := if lbl_raw.len > 0 { lbl_raw } else { default_label }
		if xv1 := rm['x1'] {
			yv1 := rm['y1'] or {
				eprintln('[prompt-assist] region_dropped reason=missing_y1 label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			xv2 := rm['x2'] or {
				eprintln('[prompt-assist] region_dropped reason=missing_x2 label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			yv2 := rm['y2'] or {
				eprintln('[prompt-assist] region_dropped reason=missing_y2 label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			if !json_is_numeric(xv1) || !json_is_numeric(yv1) || !json_is_numeric(xv2)
				|| !json_is_numeric(yv2) {
				eprintln('[prompt-assist] region_dropped reason=non_numeric label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			return parse_prompt_assist_unit_box(xv1.f64(), yv1.f64(), xv2.f64(), yv2.f64(),
				lbl, any.str())
		}
		if xv := rm['x'] {
			yv := rm['y'] or {
				eprintln('[prompt-assist] region_dropped reason=missing_y label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			wv := if v := rm['w'] {
				v
			} else if v := rm['width'] {
				v
			} else {
				eprintln('[prompt-assist] region_dropped reason=missing_w label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			hv := if v := rm['h'] {
				v
			} else if v := rm['height'] {
				v
			} else {
				eprintln('[prompt-assist] region_dropped reason=missing_h label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			if !json_is_numeric(xv) || !json_is_numeric(yv) || !json_is_numeric(wv)
				|| !json_is_numeric(hv) {
				eprintln('[prompt-assist] region_dropped reason=non_numeric_xywh label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			x := xv.f64()
			y := yv.f64()
			w := wv.f64()
			h := hv.f64()
			if w <= 0.0 || h <= 0.0 {
				eprintln('[prompt-assist] region_dropped reason=non_positive_wh label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
				return none
			}
			return parse_prompt_assist_unit_box(x, y, x + w, y + h, lbl, any.str())
		}
		eprintln('[prompt-assist] region_dropped reason=missing_keys label=${lbl} raw=${sanitize_diag_snippet(any.str())}')
		return none
	}
	if any is []json2.Any {
		arr := any.as_array()
		if arr.len == 4 && json_is_numeric(arr[0]) && json_is_numeric(arr[1])
			&& json_is_numeric(arr[2]) && json_is_numeric(arr[3]) {
			return parse_prompt_assist_unit_box(arr[0].f64(), arr[1].f64(), arr[2].f64(),
				arr[3].f64(), default_label, any.str())
		}
		if arr.len > 0 && arr[0] is []json2.Any {
			inner := arr[0].as_array()
			if inner.len == 4 && json_is_numeric(inner[0]) && json_is_numeric(inner[1])
				&& json_is_numeric(inner[2]) && json_is_numeric(inner[3]) {
				return parse_prompt_assist_unit_box(inner[0].f64(), inner[1].f64(),
					inner[2].f64(), inner[3].f64(), default_label, any.str())
			}
		}
	}
	eprintln('[prompt-assist] region_dropped reason=invalid_shape label=${default_label} raw=${sanitize_diag_snippet(any.str())}')
	return none
}

fn format_region_obj_json(r PromptAssistRegion) string {
	return '{"label":${jstr(r.label)},"x1":${r.x1:.4f},"y1":${r.y1:.4f},"x2":${r.x2:.4f},"y2":${r.y2:.4f}}'
}

fn parse_prompt_assist_named_refs_ex(raw json2.Any, existing_mimes []string, existing_b64s []string, existing_labels []string) !(string, []string, []string, []string) {
	mut out_mimes := existing_mimes.clone()
	mut out_b64s := existing_b64s.clone()
	mut out_labels := []string{cap: out_b64s.len + 4}
	mut idx_by_b64 := map[string]int{}
	for idx, b in out_b64s {
		lbl := if idx < existing_labels.len && existing_labels[idx].len > 0 {
			existing_labels[idx]
		} else {
			'ref_${idx + 1}'
		}
		out_labels << lbl
		if b.len > 0 {
			idx_by_b64[b] = idx
		}
	}
	if raw is json2.Null {
		return '', out_mimes, out_b64s, out_labels
	}
	if raw !is []json2.Any {
		return error('named_references must be an array')
	}
	arr := raw.as_array()
	if arr.len > prompt_assist_max_named_refs {
		return error('named_references exceeds ${prompt_assist_max_named_refs} entry limit')
	}
	mut refs := []PromptAssistNamedRef{}
	mut ref_slots := []int{}
	for item in arr {
		if item !is map[string]json2.Any {
			return error('named_references entries must be objects')
		}
		im := item.as_map()
		name_any := im['name'] or { return error('named_references entry missing name') }
		if name_any !is string {
			return error('named_references name must be a string')
		}
		name := sanitize_prompt_assist_ref_name(name_any.str())
		if name.len == 0 {
			return error('named_references entry has invalid name')
		}
		mut note := ''
		if nv := im['note'] {
			if nv is string {
				note = utf8_truncate_bytes(nv.trim_space(), 256)
			} else if nv !is json2.Null {
				return error('named_references note must be a string')
			}
		}
		mut has_region := false
		mut region := PromptAssistRegion{}
		if rv := im['region'] {
			if rv !is json2.Null {
				if parsed := parse_prompt_assist_region_any(rv, name) {
					has_region = true
					region = parsed
				}
			}
		}
		mut slot_idx := -1
		if imgv := im['image_b64'] {
			if imgv is string {
				if imgv.trim_space().len > 0 {
					m, b := strip_and_validate_image_b64(imgv)!
					if b.len > 0 {
						if existing_idx := idx_by_b64[b] {
							slot_idx = existing_idx
							parts := out_labels[existing_idx].split(', ')
							if name !in parts {
								out_labels[existing_idx] = '${out_labels[existing_idx]}, ${name}'
							}
						} else {
							if out_b64s.len >= prompt_assist_max_ref_images {
								return error('total reference images exceed ${prompt_assist_max_ref_images} image limit')
							}
							slot_idx = out_b64s.len
							idx_by_b64[b] = slot_idx
							out_mimes << m
							out_b64s << b
							out_labels << name
						}
					}
				}
			} else if imgv !is json2.Null {
				return error('named_references image_b64 must be a string')
			}
		}
		refs << PromptAssistNamedRef{
			name:       name
			note:       note
			has_region: has_region
			region:     region
		}
		ref_slots << slot_idx
	}
	mut summary_parts := []string{cap: refs.len}
	for i, r in refs {
		mut desc := r.name
		if ref_slots[i] >= 0 {
			desc += ' (ref slot #${ref_slots[i] + 1})'
		}
		if r.has_region {
			desc += ' [${r.region.x1:.2f},${r.region.y1:.2f},${r.region.x2:.2f},${r.region.y2:.2f}]'
		}
		if r.note.len > 0 {
			desc += ': ${r.note}'
		}
		summary_parts << desc
	}
	return utf8_truncate_bytes(summary_parts.join('; '), 2048), out_mimes, out_b64s, out_labels
}

fn parse_raw_save_references(any json2.Any) []PromptAssistSaveRefOp {
	if any !is []json2.Any {
		if any !is json2.Null {
			eprintln('[prompt-assist] save_ref_dropped reason=not_array raw=${sanitize_diag_snippet(any.str())}')
		}
		return []PromptAssistSaveRefOp{}
	}
	mut out := []PromptAssistSaveRefOp{}
	arr := any.as_array()
	for i, item in arr {
		if out.len >= prompt_assist_max_save_refs {
			eprintln('[prompt-assist] save_ref_dropped reason=cap_exceeded remaining=${arr.len - i}')
			break
		}
		if item !is map[string]json2.Any {
			eprintln('[prompt-assist] save_ref_dropped reason=not_object raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		im := item.as_map()
		name_raw := if nv := im['name'] {
			if nv !is json2.Null { nv.str() } else { '' }
		} else {
			''
		}
		name := sanitize_prompt_assist_ref_name(name_raw)
		if name.len == 0 {
			eprintln('[prompt-assist] save_ref_dropped reason=invalid_name raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		src_raw := if sv := im['source'] {
			if sv !is json2.Null { sv.str() } else { 'latest' }
		} else {
			'latest'
		}
		source := normalize_prompt_assist_source_id(src_raw)
		if source.len == 0 {
			eprintln('[prompt-assist] save_ref_dropped reason=invalid_source raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		mut has_region := false
		mut region := PromptAssistRegion{}
		if rv := im['region'] {
			if rv !is json2.Null {
				if parsed := parse_prompt_assist_region_any(rv, name) {
					has_region = true
					region = parsed
				}
			}
		}
		note := if nv := im['note'] {
			if nv !is json2.Null { utf8_truncate_bytes(nv.str().trim_space(), 256) } else { '' }
		} else {
			''
		}
		out << PromptAssistSaveRefOp{
			name:       name
			source:     source
			has_region: has_region
			region:     region
			note:       note
		}
	}
	return out
}

fn parse_raw_composite_ops(any json2.Any) []PromptAssistCompositeOp {
	if any !is []json2.Any {
		if any !is json2.Null {
			eprintln('[prompt-assist] composite_op_dropped reason=not_array raw=${sanitize_diag_snippet(any.str())}')
		}
		return []PromptAssistCompositeOp{}
	}
	mut out := []PromptAssistCompositeOp{}
	arr := any.as_array()
	for i, item in arr {
		if out.len >= prompt_assist_max_layers {
			eprintln('[prompt-assist] composite_op_dropped reason=cap_exceeded remaining=${arr.len - i}')
			break
		}
		if item !is map[string]json2.Any {
			eprintln('[prompt-assist] composite_op_dropped reason=not_object raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		im := item.as_map()
		mut ref_raw := ''
		for rk in ['ref', 'source', 'src', 'ref_name', 'image', 'target'] {
			if rv := im[rk] {
				if rv !is json2.Null {
					cand := rv.str().trim_space()
					if cand.len > 0 {
						ref_raw = cand
						break
					}
				}
			}
		}
		ref_name := normalize_prompt_assist_source_id(ref_raw)
		mut kind := ''
		for kk in ['kind', 'type', 'layer_type'] {
			if kv := im[kk] {
				if kv !is json2.Null && kv.str().trim_space().len > 0 {
					kind = normalize_prompt_assist_layer_kind(kv.str())
					break
				}
			}
		}
		if kind.len == 0 {
			has_svg := if sv := im['svg'] {
				sv !is json2.Null && sv.str().trim_space().len > 0
			} else if smv := im['svg_markup'] {
				smv !is json2.Null && smv.str().trim_space().len > 0
			} else {
				false
			}
			has_shapes := if shv := im['shapes'] {
				shv is []json2.Any && shv.as_array().len > 0
			} else {
				false
			}
			has_text := if tx := im['text'] {
				tx is string && tx.trim_space().len > 0
			} else {
				false
			}
			mut has_adj := false
			for ak in ['adjust', 'adjustments', 'color', 'brightness', 'contrast', 'saturation',
				'hue_deg', 'exposure', 'gamma', 'blur_px', 'grayscale', 'invert_colors'] {
				if av := im[ak] {
					if av !is json2.Null {
						has_adj = true
						break
					}
				}
			}
			kind = if has_svg {
				'svg'
			} else if has_shapes {
				'vector'
			} else if has_text {
				'text'
			} else if has_adj && ref_name.len == 0 {
				'adjustment'
			} else {
				'ref'
			}
		}
		if kind == 'ref' && ref_name.len == 0 {
			eprintln('[prompt-assist] composite_op_dropped reason=invalid_ref raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		mut svg := ''
		for sk in ['svg', 'svg_markup'] {
			if sv := im[sk] {
				if sv !is json2.Null {
					raw_svg := sv.str()
					if raw_svg.trim_space().len > 0 {
						san_svg := sanitize_prompt_assist_svg(raw_svg) or {
							eprintln('[prompt-assist] composite_op_dropped reason=unsafe_svg err=${err.msg()}')
							svg = '__unsafe__'
							break
						}
						svg = san_svg
						break
					}
				}
			}
		}
		if svg == '__unsafe__' {
			continue
		}
		if kind == 'svg' && svg.len == 0 {
			eprintln('[prompt-assist] composite_op_dropped reason=empty_svg raw=${sanitize_diag_snippet(item.str())}')
			continue
		}
		name := if nv := im['name'] {
			if nv !is json2.Null { sanitize_prompt_assist_layer_name(nv.str()) } else { '' }
		} else {
			''
		}
		mut visible := true
		if vv := im['visible'] {
			if vv !is json2.Null {
				vis_v, bad_v := parse_bool_lenient(vv, true)
				visible = vis_v
				if bad_v {
					eprintln('[prompt-assist] composite_op_dropped reason=invalid_visible raw=${sanitize_diag_snippet(vv.str())}')
				}
			}
		}
		z_index := if zv := im['z_index'] {
			if json_is_numeric(zv) { clamp_int(zv.int(), -100, 100) } else { 0 }
		} else {
			0
		}
		blend_mode := if bv := im['blend_mode'] {
			if bv !is json2.Null { normalize_prompt_assist_blend_mode(bv.str()) } else { 'normal' }
		} else {
			'normal'
		}
		mask_shapes := if msv := im['mask_shapes'] {
			parse_prompt_assist_mask_shapes(msv)
		} else {
			[]PromptAssistMaskShape{}
		}
		mask_feather := if mfv := im['mask_feather'] {
			if json_is_numeric(mfv) { clamp_int(mfv.int(), 0, 64) } else { 0 }
		} else {
			0
		}
		mask_invert, _ := if miv := im['mask_invert'] {
			parse_bool_lenient(miv, false)
		} else {
			false, false
		}
		cutout_bg, _ := if cbv := im['cutout_bg'] {
			parse_bool_lenient(cbv, false)
		} else {
			false, false
		}
		transform := parse_prompt_assist_layer_transform(im)
		adjust := parse_prompt_assist_layer_adjust(im)
		mut shapes := if shv := im['shapes'] {
			parse_prompt_assist_vector_shapes(shv)
		} else {
			[]PromptAssistVectorShape{}
		}
		if kind == 'text' && shapes.len == 0 {
			if tx := im['text'] {
				if tx is string && tx.trim_space().len > 0 {
					shapes = parse_prompt_assist_vector_shapes(json2.Any([json2.Any({
						'type':         json2.Any('text')
						'text':         tx
						'x1':           if v := im['x1'] {
							v
						} else if v2 := im['x'] {
							v2
						} else {
							json2.Any(0.1)
						}
						'y1':           if v := im['y1'] {
							v
						} else if v2 := im['y'] {
							v2
						} else {
							json2.Any(0.1)
						}
						'fill':         if v := im['fill'] { v } else { json2.Any('#ffffff') }
						'stroke':       if v := im['stroke'] { v } else { json2.Any('') }
						'stroke_width': if v := im['stroke_width'] { v } else { json2.Any(0) }
						'opacity':      if v := im['opacity'] { v } else { json2.Any(1.0) }
						'font_size':    if v := im['font_size'] { v } else { json2.Any(24) }
						'font_family':  if v := im['font_family'] {
							v
						} else {
							json2.Any('sans-serif')
						}
					})]))
				}
			}
		}
		mut has_src := false
		mut src_reg := PromptAssistRegion{}
		for sk in ['src_region', 'source_region'] {
			if srv := im[sk] {
				if srv !is json2.Null {
					if parsed := parse_prompt_assist_region_any(srv, ref_name) {
						has_src = true
						src_reg = parsed
					}
					break
				}
			}
		}
		mut has_dst := false
		mut dst_reg := PromptAssistRegion{}
		for dk in ['dst_region', 'target_region'] {
			if drv := im[dk] {
				if drv !is json2.Null {
					if parsed := parse_prompt_assist_region_any(drv, ref_name) {
						has_dst = true
						dst_reg = parsed
					}
					break
				}
			}
		}
		feather := if fv := im['feather'] {
			if json_is_numeric(fv) {
				clamp_int(fv.int(), 0, 64)
			} else {
				eprintln('[prompt-assist] composite_op_dropped reason=invalid_feather raw=${sanitize_diag_snippet(fv.str())}')
				16
			}
		} else {
			16
		}
		opacity := if ov := im['opacity'] {
			if json_is_numeric(ov) && !math.is_nan(ov.f64()) && !math.is_inf(ov.f64(), 0) {
				clamp_f64(ov.f64(), 0.0, 1.0)
			} else {
				eprintln('[prompt-assist] composite_op_dropped reason=invalid_opacity raw=${sanitize_diag_snippet(ov.str())}')
				1.0
			}
		} else {
			1.0
		}
		mut protect := false
		if pv := im['protect'] {
			if pv !is json2.Null {
				p_val, bad_p := parse_bool_lenient(pv, false)
				protect = p_val
				if bad_p {
					eprintln('[prompt-assist] composite_op_dropped reason=invalid_protect raw=${sanitize_diag_snippet(pv.str())}')
				}
			}
		}
		out << PromptAssistCompositeOp{
			ref_name:       ref_name
			has_src_region: has_src
			src_region:     src_reg
			has_dst_region: has_dst
			dst_region:     dst_reg
			feather:        feather
			opacity:        opacity
			protect:        protect
			kind:           kind
			name:           name
			visible:        visible
			z_index:        z_index
			blend_mode:     blend_mode
			mask_shapes:    mask_shapes
			mask_feather:   mask_feather
			mask_invert:    mask_invert
			cutout_bg:      cutout_bg
			transform:      transform
			adjust:         adjust
			shapes:         shapes
			svg:            svg
		}
	}
	return out
}

fn format_save_references_json(ops []PromptAssistSaveRefOp) string {
	mut items := []string{cap: ops.len}
	for op in ops {
		reg_field := if op.has_region {
			',"region":${format_region_obj_json(op.region)}'
		} else {
			''
		}
		items << '{"name":${jstr(op.name)},"source":${jstr(op.source)}${reg_field},"note":${jstr(op.note)}}'
	}
	return items.join(',')
}

fn format_composite_ops_json(ops []PromptAssistCompositeOp) string {
	mut items := []string{cap: ops.len}
	for op in ops {
		src_f := if op.has_src_region {
			',"src_region":${format_region_obj_json(op.src_region)}'
		} else {
			''
		}
		dst_f := if op.has_dst_region {
			',"dst_region":${format_region_obj_json(op.dst_region)}'
		} else {
			''
		}
		mut extra := ''
		if op.kind.len > 0 && op.kind != 'ref' {
			extra += ',"kind":${jstr(op.kind)}'
		}
		if op.name.len > 0 {
			extra += ',"name":${jstr(op.name)}'
		}
		if !op.visible {
			extra += ',"visible":false'
		}
		if op.z_index != 0 {
			extra += ',"z_index":${op.z_index}'
		}
		if op.blend_mode.len > 0 && op.blend_mode != 'normal' {
			extra += ',"blend_mode":${jstr(op.blend_mode)}'
		}
		if op.mask_shapes.len > 0 {
			extra += ',"mask_shapes":[${format_mask_shapes_json(op.mask_shapes)}]'
		}
		if op.mask_feather > 0 {
			extra += ',"mask_feather":${op.mask_feather}'
		}
		if op.mask_invert {
			extra += ',"mask_invert":true'
		}
		if op.cutout_bg {
			extra += ',"cutout_bg":true'
		}
		if has_non_default_transform(op.transform) {
			extra += ',"transform":${format_layer_transform_json(op.transform)}'
		}
		if has_non_default_adjust(op.adjust) {
			extra += ',"adjust":${format_layer_adjust_json(op.adjust)}'
		}
		if op.shapes.len > 0 {
			extra += ',"shapes":[${format_vector_shapes_json(op.shapes)}]'
		}
		if op.svg.len > 0 {
			extra += ',"svg":${jstr(op.svg)}'
		}
		items << '{"ref":${jstr(op.ref_name)}${src_f}${dst_f},"feather":${op.feather},"opacity":${op.opacity:.2f},"protect":${op.protect}${extra}}'
	}
	return items.join(',')
}

fn prompt_assist_regions_all_background_labels(regions []PromptAssistRegion) bool {
	if regions.len == 0 {
		return false
	}
	for r in regions {
		lbl := r.label.trim_space().to_lower()
		if lbl !in ['background', 'sky', 'backdrop', 'bg'] {
			return false
		}
	}
	return true
}

fn normalize_prompt_assist_history(raw json2.Any) !string {
	if raw is json2.Null {
		return ''
	}
	if raw is string {
		return utf8_truncate_bytes(raw.trim_space(), prompt_assist_max_history_len)
	}
	if raw is []json2.Any {
		mut lines := []string{}
		mut approx_len := 0
		for i, item in raw.as_array() {
			if i >= prompt_assist_max_history_items || approx_len >= prompt_assist_max_history_len {
				break
			}
			mut line := ''
			if item is string {
				line = item.trim_space()
			} else if item is map[string]json2.Any {
				im := item.as_map()
				pass_num := if pv := im['pass'] {
					if json_is_numeric(pv) { pv.int() } else { i + 1 }
				} else {
					i + 1
				}
				summary := if sv := im['summary'] {
					if sv !is json2.Null { sv.str().trim_space() } else { '' }
				} else {
					''
				}
				pr := if pv2 := im['prompt'] {
					if pv2 !is json2.Null { pv2.str().trim_space() } else { '' }
				} else {
					''
				}
				if summary.len > 0 && pr.len > 0 {
					line = 'Pass ${pass_num}: ${summary} (${pr})'
				} else if summary.len > 0 {
					line = 'Pass ${pass_num}: ${summary}'
				} else if pr.len > 0 {
					line = 'Pass ${pass_num}: ${pr}'
				}
			} else if item !is json2.Null {
				return error('history entries must be objects or strings')
			}
			if line.len > 0 {
				lines << line
				approx_len += line.len + 1
			}
		}
		return utf8_truncate_bytes(lines.join('\n').trim_space(), prompt_assist_max_history_len)
	}
	return error('history must be a string or array')
}

fn normalize_workflow_edit_mode(raw string) string {
	return match raw.trim_space().to_lower() {
		'img2img', 'inpaint', 'composite', 'generate' { raw.trim_space().to_lower() }
		else { 'img2img' }
	}
}

fn normalize_workflow_status(raw string) string {
	return match raw.trim_space().to_lower() {
		'pending', 'active', 'done', 'skipped', 'failed' { raw.trim_space().to_lower() }
		else { 'pending' }
	}
}

fn parse_workflow_step_map(im map[string]json2.Any, fallback_step int) PromptAssistWorkflowStep {
	step_num := if sv := im['step'] {
		if json_is_numeric(sv) {
			clamp_int(sv.int(), 1, prompt_assist_max_workflow_steps)
		} else {
			fallback_step
		}
	} else {
		fallback_step
	}
	title := if tv := im['title'] {
		if tv !is json2.Null { utf8_truncate_bytes(tv.str().trim_space(), 120) } else { '' }
	} else {
		''
	}
	goal := if gv := im['goal'] {
		if gv !is json2.Null { utf8_truncate_bytes(gv.str().trim_space(), 256) } else { '' }
	} else {
		''
	}
	em_raw := if ev := im['edit_mode'] {
		if ev !is json2.Null { ev.str() } else { 'img2img' }
	} else {
		'img2img'
	}
	bi_raw := if bv := im['base_image'] {
		if bv !is json2.Null { bv.str() } else { '' }
	} else {
		''
	}
	sa_raw := if sav := im['save_as'] {
		if sav !is json2.Null { sav.str() } else { '' }
	} else {
		''
	}
	st_raw := if stv := im['status'] {
		if stv !is json2.Null { stv.str() } else { 'pending' }
	} else {
		'pending'
	}
	return PromptAssistWorkflowStep{
		step:       step_num
		title:      title
		goal:       goal
		edit_mode:  normalize_workflow_edit_mode(em_raw)
		base_image: normalize_prompt_assist_source_id(bi_raw)
		save_as:    sanitize_prompt_assist_ref_name(sa_raw)
		status:     normalize_workflow_status(st_raw)
	}
}

fn parse_raw_workflow_plan(any json2.Any) []PromptAssistWorkflowStep {
	if any !is []json2.Any {
		return []PromptAssistWorkflowStep{}
	}
	mut out := []PromptAssistWorkflowStep{}
	for i, item in any.as_array() {
		if i >= prompt_assist_max_workflow_steps {
			break
		}
		if item !is map[string]json2.Any {
			continue
		}
		out << parse_workflow_step_map(item.as_map(), i + 1)
	}
	return out
}

fn parse_prompt_assist_workflow_plan_input(raw json2.Any) !string {
	if raw is json2.Null {
		return ''
	}
	if raw !is []json2.Any {
		return error('workflow_plan must be an array')
	}
	arr := raw.as_array()
	if arr.len > prompt_assist_max_workflow_steps {
		return error('workflow_plan exceeds ${prompt_assist_max_workflow_steps} step limit')
	}
	mut lines := []string{cap: arr.len}
	for i, item in arr {
		if item !is map[string]json2.Any {
			return error('workflow_plan entries must be objects')
		}
		st := parse_workflow_step_map(item.as_map(), i + 1)
		mut meta := '${st.status}, mode=${st.edit_mode}'
		if st.base_image.len > 0 {
			meta += ', base=${st.base_image}'
		}
		if st.save_as.len > 0 {
			meta += ', save_as=${st.save_as}'
		}
		label := if st.title.len > 0 { st.title } else { st.goal }
		desc := if st.title.len > 0 && st.goal.len > 0 {
			'${st.title} — ${st.goal}'
		} else {
			label
		}
		lines << 'Step ${st.step} [${meta}]: ${desc}'
	}
	return utf8_truncate_bytes(lines.join('\n'), 3072)
}

fn format_workflow_plan_json(steps []PromptAssistWorkflowStep) string {
	mut items := []string{cap: steps.len}
	for st in steps {
		items << '{"step":${st.step},"title":${jstr(st.title)},"goal":${jstr(st.goal)},"edit_mode":${jstr(st.edit_mode)},"base_image":${jstr(st.base_image)},"save_as":${jstr(st.save_as)},"status":${jstr(st.status)}}'
	}
	return items.join(',')
}

fn extract_balanced_json_object(raw string) ?string {
	start := raw.index('{') or { return none }
	mut in_str := false
	mut escaped := false
	mut depth := 0
	for i := start; i < raw.len; i++ {
		ch := raw[i]
		if in_str {
			if escaped {
				escaped = false
			} else if ch == `\\` {
				escaped = true
			} else if ch == `"` {
				in_str = false
			}
			continue
		}
		if ch == `"` {
			in_str = true
		} else if ch == `{` {
			depth++
		} else if ch == `}` {
			depth--
			if depth == 0 {
				return raw[start..i + 1]
			}
		}
	}
	return none
}

fn sanitize_llm_json_object(raw string) string {
	mut out := []u8{cap: raw.len + 16}
	mut in_str := false
	mut escaped := false
	for i := 0; i < raw.len; i++ {
		ch := raw[i]
		if in_str {
			if escaped {
				out << ch
				escaped = false
			} else if ch == `\\` {
				out << ch
				escaped = true
			} else if ch == `"` {
				out << ch
				in_str = false
			} else if ch == `\n` {
				out << `\\`
				out << `n`
			} else if ch == `\r` {
				out << `\\`
				out << `r`
			} else if ch == `\t` {
				out << `\\`
				out << `t`
			} else {
				out << ch
			}
			continue
		}
		if ch == `"` {
			out << ch
			in_str = true
			continue
		}
		if ch == `,` {
			mut j := i + 1
			for j < raw.len && raw[j] in [` `, `\t`, `\r`, `\n`] {
				j++
			}
			if j < raw.len && raw[j] in [`}`, `]`] {
				continue
			}
		}
		out << ch
	}
	return out.bytestr()
}

fn decode_prompt_assist_json_object(cleaned string) !(map[string]json2.Any, string) {
	if cleaned.trim_space().len == 0 {
		return error('empty response content')
	}
	cand := extract_balanced_json_object(cleaned) or { cleaned }
	mut strict_err := ''
	if decoded := json2.decode[json2.Any](cand) {
		if decoded is map[string]json2.Any {
			return decoded.as_map(), ''
		}
		strict_err = 'JSON root must be an object'
	} else {
		strict_err = err.msg()
	}
	san := sanitize_llm_json_object(cand)
	if san != cand {
		if decoded2 := json2.decode[json2.Any](san) {
			if decoded2 is map[string]json2.Any {
				return decoded2.as_map(), ''
			}
			return error('JSON root must be an object')
		}
	}
	return error(strict_err)
}

fn sanitize_diag_snippet(s string) string {
	clean := s.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ').trim_space()
	return utf8_truncate_bytes(clean, 120)
}

fn log_prompt_assist_parse_failure(action string, parse_err string, cleaned string) {
	head := sanitize_diag_snippet(cleaned)
	tail_src := if cleaned.len > 120 {
		mut cut := cleaned.len - 120
		for cut < cleaned.len && (cleaned[cut] & 0xc0) == 0x80 {
			cut++
		}
		cleaned[cut..]
	} else {
		cleaned
	}
	tail := sanitize_diag_snippet(tail_src)
	eprintln('[prompt-assist] parse_failed action=${action} err=${parse_err} len=${cleaned.len} head=${head} tail=${tail}')
}
