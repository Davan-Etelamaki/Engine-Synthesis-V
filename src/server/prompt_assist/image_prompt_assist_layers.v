// Photoshop-style multi-layer composition schema, validation, and fail-closed
// SVG sanitizer for AI Edit prompt-assist responses. Supports reference cutout
// masks, 2D affine transforms, color/tone adjustments, 30 blend modes, vector
// shape/text layers, and strict XSS/SSRF/XXE-hardened inline SVG layers.
module prompt_assist
import server.infra
import server.wire

import json2
import math
import strings

const prompt_assist_max_layers = 12
const prompt_assist_max_layer_name_len = 64
const prompt_assist_max_mask_shapes = 16
const prompt_assist_max_shape_points = 64
const prompt_assist_max_path_d_len = 2048
const prompt_assist_max_vector_shapes = 32
const prompt_assist_max_shape_text_len = 256
const prompt_assist_max_svg_bytes = 32768

pub const prompt_assist_blend_modes = [
	'normal',
	'dissolve',
	'pass-through',
	'darken',
	'multiply',
	'color-burn',
	'linear-burn',
	'darker-color',
	'lighten',
	'screen',
	'color-dodge',
	'linear-dodge',
	'lighter-color',
	'overlay',
	'soft-light',
	'hard-light',
	'vivid-light',
	'linear-light',
	'pin-light',
	'hard-mix',
	'difference',
	'exclusion',
	'subtract',
	'divide',
	'grain-extract',
	'grain-merge',
	'hue',
	'saturation',
	'color',
	'luminosity',
]

const prompt_assist_layer_kinds = [
	'ref',
	'image',
	'raster',
	'mask',
	'fill',
	'group',
	'vector',
	'svg',
	'text',
	'adjustment',
]

const prompt_assist_mask_shape_types = [
	'rect',
	'round_rect',
	'ellipse',
	'circle',
	'polygon',
	'path',
]

const prompt_assist_vector_shape_types = [
	'rect',
	'round_rect',
	'ellipse',
	'line',
	'polygon',
	'polyline',
	'path',
	'text',
]

const prompt_assist_font_families = [
	'sans-serif',
	'serif',
	'monospace',
	'system-ui',
	'arial',
	'helvetica',
	'georgia',
	'times',
	'courier',
]

pub struct PromptAssistPoint {
pub:
	x f64
	y f64
}

pub struct PromptAssistMaskShape {
pub:
	shape_type string
	x1         f64
	y1         f64
	x2         f64
	y2         f64
	cx         f64
	cy         f64
	rx         f64
	ry         f64
	r          f64
	points     []PromptAssistPoint
	d          string
}

pub struct PromptAssistLayerTransform {
pub:
	scale_x    f64 = 1.0
	scale_y    f64 = 1.0
	rotate_deg f64
	skew_x_deg f64
	skew_y_deg f64
	flip_h     bool
	flip_v     bool
	offset_x   f64
	offset_y   f64
	anchor_x   f64 = 0.5
	anchor_y   f64 = 0.5
}

pub struct PromptAssistLayerAdjust {
pub:
	brightness    f64
	contrast      f64
	saturation    f64
	hue_deg       f64
	exposure      f64
	gamma         f64 = 1.0
	blur_px       f64
	grayscale     f64
	invert_colors f64
}

pub struct PromptAssistVectorShape {
pub:
	shape_type   string
	x1           f64
	y1           f64
	x2           f64
	y2           f64
	cx           f64
	cy           f64
	rx           f64
	ry           f64
	r            f64
	points       []PromptAssistPoint
	d            string
	fill         string
	stroke       string
	stroke_width f64
	opacity      f64 = 1.0
	text         string
	font_size    f64    = 24.0
	font_family  string = 'sans-serif'
}

fn pa_finite_f64(v json2.Any, fallback f64) f64 {
	if !infra.json_is_numeric(v) {
		return fallback
	}
	f := v.f64()
	if math.is_nan(f) || math.is_inf(f, 0) {
		return fallback
	}
	return f
}

fn pa_read_clamped(m map[string]json2.Any, key string, fallback f64, lo f64, hi f64) f64 {
	if v := m[key] {
		return clamp_f64(pa_finite_f64(v, fallback), lo, hi)
	}
	return fallback
}

fn pa_read_unit_opt(m map[string]json2.Any, key string) (f64, bool) {
	v := m[key] or { return 0.0, false }
	if !infra.json_is_numeric(v) {
		return 0.0, false
	}
	f := v.f64()
	if math.is_nan(f) || math.is_inf(f, 0) || f < 0.0 || f > 1.0 {
		return 0.0, false
	}
	return f, true
}

pub fn sanitize_prompt_assist_layer_name(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return ''
	}
	mut out := []u8{cap: prompt_assist_max_layer_name_len}
	for ch in trimmed.bytes() {
		if out.len >= prompt_assist_max_layer_name_len {
			break
		}
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` || ch == `.` || ch == ` `
		if ok {
			out << ch
		}
	}
	return out.bytestr().trim_space()
}

pub fn normalize_prompt_assist_layer_kind(raw string) string {
	k := raw.trim_space().to_lower()
	if k in prompt_assist_layer_kinds {
		return k
	}
	if k.len > 0 {
		eprintln('[prompt-assist] layer_field_coerced field=kind len=${raw.len} default=ref')
	}
	return 'ref'
}

pub fn normalize_prompt_assist_blend_mode(raw string) string {
	b := raw.trim_space().to_lower().replace('_', '-')
	if b in prompt_assist_blend_modes {
		return b
	}
	if b.len > 0 {
		eprintln('[prompt-assist] layer_field_coerced field=blend_mode len=${raw.len} default=normal')
	}
	return 'normal'
}

pub fn sanitize_prompt_assist_path_d(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return ''
	}
	mut out := []u8{cap: if trimmed.len < prompt_assist_max_path_d_len {
		trimmed.len
	} else {
		prompt_assist_max_path_d_len
	}}
	mut dropped := 0
	for ch in trimmed.bytes() {
		if out.len >= prompt_assist_max_path_d_len {
			dropped++
			break
		}
		is_cmd := ch in [`M`, `m`, `L`, `l`, `H`, `h`, `V`, `v`, `C`, `c`, `S`, `s`, `Q`, `q`,
			`T`, `t`, `A`, `a`, `Z`, `z`]
		is_num := (ch >= `0` && ch <= `9`) || ch in [`.`, `,`, `+`, `-`, `e`, `E`, ` `, `\t`, `\r`, `\n`]
		if is_cmd || is_num {
			out << ch
		} else {
			dropped++
		}
	}
	if dropped > 0 {
		eprintln('[prompt-assist] path_d_sanitized dropped=${dropped} out_len=${out.len}')
	}
	return out.bytestr().trim_space()
}

pub fn validate_prompt_assist_css_color(raw string) string {
	s := raw.trim_space().to_lower()
	if s.len == 0 {
		return ''
	}
	if s == 'none' || s == 'transparent' {
		return s
	}
	if s.starts_with('#') {
		hex := s[1..]
		if hex.len !in [3, 4, 6, 8] {
			return ''
		}
		for ch in hex.bytes() {
			ok := (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)
			if !ok {
				return ''
			}
		}
		return s
	}
	if (s.starts_with('rgb(') || s.starts_with('rgba(')) && s.ends_with(')') {
		open := s.index('(') or { return '' }
		inner := s[open + 1..s.len - 1]
		for ch in inner.bytes() {
			ok := (ch >= `0` && ch <= `9`) || ch in [`.`, `,`, ` `, `%`]
			if !ok {
				return ''
			}
		}
		return s
	}
	eprintln('[prompt-assist] color_dropped field=color len=${raw.len}')
	return ''
}

fn normalize_prompt_assist_font_family(raw string) string {
	f := raw.trim_space().to_lower()
	if f in prompt_assist_font_families {
		return f
	}
	return 'sans-serif'
}

fn svg_has_event_handler_attr(low string) bool {
	mut pos := 0
	for pos + 3 < low.len {
		rel := low[pos..].index('on') or { return false }
		idx := pos + rel
		prev_ok := idx == 0 || low[idx - 1] in [` `, `\t`, `\r`, `\n`, `\f`, `<`, `/`, `"`, `'`]
		if prev_ok {
			mut j := idx + 2
			for j < low.len && low[j] >= `a` && low[j] <= `z` {
				j++
			}
			if j > idx + 2 {
				mut k := j
				for k < low.len && low[k] in [` `, `\t`, `\r`, `\n`, `\f`] {
					k++
				}
				if k < low.len && low[k] == `=` {
					return true
				}
			}
		}
		pos = idx + 2
	}
	return false
}

fn svg_has_external_href(low string) bool {
	mut pos := 0
	for pos + 4 < low.len {
		rel := low[pos..].index('href') or { return false }
		idx := pos + rel
		prev_ok := idx == 0 || low[idx - 1] in [` `, `\t`, `\r`, `\n`, `\f`, `:`, `/`, `"`, `'`]
		if prev_ok {
			mut k := idx + 4
			for k < low.len && low[k] in [` `, `\t`, `\r`, `\n`, `\f`] {
				k++
			}
			if k < low.len && low[k] == `=` {
				k++
				for k < low.len && low[k] in [` `, `\t`, `\r`, `\n`, `\f`] {
					k++
				}
				if k >= low.len {
					return true
				}
				q := low[k]
				if q != `"` && q != `'` {
					return true
				}
				end := low[k + 1..].index_u8(q)
				if end < 0 {
					return true
				}
				val := low[k + 1..k + 1 + end].trim_space()
				if val.len == 0 || !val.starts_with('#') {
					return true
				}
			}
		}
		pos = idx + 4
	}
	return false
}

pub fn svg_has_external_url(low string) bool {
	mut pos := 0
	for pos + 4 < low.len {
		rel := low[pos..].index('url(') or { return false }
		idx := pos + rel
		prev_ok := idx == 0 || !((low[idx - 1] >= `a` && low[idx - 1] <= `z`)
			|| (low[idx - 1] >= `0` && low[idx - 1] <= `9`))
		if prev_ok {
			close_rel := low[idx + 4..].index_u8(`)`)
			if close_rel < 0 {
				return true
			}
			mut val := low[idx + 4..idx + 4 + close_rel].trim_space()
			if val.len >= 2 && ((val[0] == `"` && val[val.len - 1] == `"`)
				|| (val[0] == `'` && val[val.len - 1] == `'`)) {
				val = val[1..val.len - 1].trim_space()
			}
			if val.len < 2 || val[0] != `#` {
				return true
			}
			for ch in val[1..].bytes() {
				ok := (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) || ch == `_` || ch == `-`
				if !ok {
					return true
				}
			}
		}
		pos = idx + 4
	}
	return false
}

fn svg_strip_allowed_xmlns_attr(low string, attr string, allowed_uri string) string {
	mut out := strings.new_builder(low.len)
	mut pos := 0
	for pos < low.len {
		rel := low[pos..].index(attr) or {
			out.write_string(low[pos..])
			break
		}
		idx := pos + rel
		prev_ok := idx == 0 || low[idx - 1] in [` `, `\t`, `\r`, `\n`, `\f`]
		if !prev_ok {
			out.write_string(low[pos..idx + attr.len])
			pos = idx + attr.len
			continue
		}
		mut k := idx + attr.len
		for k < low.len && low[k] in [` `, `\t`, `\r`, `\n`, `\f`] {
			k++
		}
		if k >= low.len || low[k] != `=` {
			out.write_string(low[pos..idx + attr.len])
			pos = idx + attr.len
			continue
		}
		k++
		for k < low.len && low[k] in [` `, `\t`, `\r`, `\n`, `\f`] {
			k++
		}
		if k >= low.len || (low[k] != `"` && low[k] != `'`) {
			out.write_string(low[pos..idx + attr.len])
			pos = idx + attr.len
			continue
		}
		q := low[k]
		end_rel := low[k + 1..].index_u8(q)
		if end_rel < 0 {
			out.write_string(low[pos..])
			break
		}
		val := low[k + 1..k + 1 + end_rel]
		if val == allowed_uri {
			out.write_string(low[pos..idx])
			pos = k + 1 + end_rel + 1
			continue
		}
		out.write_string(low[pos..k + 1 + end_rel + 1])
		pos = k + 1 + end_rel + 1
	}
	return out.str()
}

fn svg_ensure_xmlns(trimmed string) string {
	gt := trimmed.index_u8(`>`)
	if gt < 0 {
		return trimmed
	}
	open_low := trimmed[..gt].to_lower()
	if open_low.contains('xmlns') {
		return trimmed
	}
	if trimmed.len > 4 && (trimmed[4] in [` `, `\t`, `\r`, `\n`, `/`, `>`]) {
		return '${trimmed[..4]} xmlns="http://www.w3.org/2000/svg"${trimmed[4..]}'
	}
	return trimmed
}

fn svg_count_tag_token(low string, tok string) int {
	mut count := 0
	mut pos := 0
	for pos + tok.len <= low.len {
		rel := low[pos..].index(tok) or { break }
		idx := pos + rel
		after := idx + tok.len
		boundary_ok := if tok.ends_with('>') {
			true
		} else {
			after < low.len && low[after] in [` `, `\t`, `\r`, `\n`, `\f`, `/`, `>`]
		}
		if boundary_ok {
			count++
		}
		pos = idx + tok.len
	}
	return count
}

fn svg_strip_text_element_bodies(low string) string {
	mut out := strings.new_builder(low.len)
	mut pos := 0
	for pos < low.len {
		rel := low[pos..].index('<text') or {
			out.write_string(low[pos..])
			break
		}
		start := pos + rel
		after := start + 5
		if after >= low.len || low[after] !in [` `, `\t`, `\r`, `\n`, `\f`, `>`] {
			out.write_string(low[pos..after])
			pos = after
			continue
		}
		gt_rel := low[after..].index_u8(`>`)
		if gt_rel < 0 {
			out.write_string(low[pos..])
			break
		}
		open_end := after + gt_rel + 1
		// Preserve the full <text ...> opening tag so attributes are still scanned for //.
		out.write_string(low[pos..open_end])
		close_rel := low[open_end..].index('</text>') or {
			out.write_string(low[open_end..])
			break
		}
		body := low[open_end..open_end + close_rel]
		// If a nested tag appears inside <text>, keep scanning normally to avoid hiding markup.
		if body.contains('<') {
			out.write_string(body)
		}
		out.write_string('</text>')
		pos = open_end + close_rel + 7
	}
	return out.str()
}

const prompt_assist_svg_allowed_tags = [
	'svg',
	'g',
	'defs',
	'path',
	'rect',
	'circle',
	'ellipse',
	'line',
	'polyline',
	'polygon',
	'text',
	'tspan',
	'lineargradient',
	'radialgradient',
	'stop',
	'clippath',
	'mask',
	'pattern',
	'title',
	'desc',
]

fn svg_find_disallowed_tag(low string) string {
	mut pos := 0
	for pos < low.len {
		rel := low[pos..].index_u8(`<`)
		if rel < 0 {
			break
		}
		mut i := pos + rel + 1
		if i < low.len && low[i] == `/` {
			i++
		}
		start := i
		for i < low.len {
			ch := low[i]
			is_name_ch := (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) || ch == `:`
				|| ch == `_` || ch == `-` || ch == `.`
			if !is_name_ch {
				break
			}
			i++
		}
		if i > start {
			tag := low[start..i]
			if tag !in prompt_assist_svg_allowed_tags {
				return tag
			}
		} else if i < low.len && (low[i] == `!` || low[i] == `?`) {
			return low[i..i + 1]
		}
		pos = if i > start { i } else { pos + rel + 1 }
	}
	return ''
}

fn svg_style_has_css_escape(low string) bool {
	mut pos := 0
	for pos < low.len {
		rel := low[pos..].index_u8(`<`)
		if rel < 0 {
			return false
		}
		mut i := pos + rel + 1
		if i < low.len && low[i] == `/` {
			i++
		}
		// Skip tag name
		for i < low.len && low[i] !in [` `, `\t`, `\r`, `\n`, `\f`, `/`, `>`] {
			i++
		}
		// Scan attributes inside tag
		for i < low.len && low[i] != `>` {
			for i < low.len && low[i] in [` `, `\t`, `\r`, `\n`, `\f`, `/`] {
				i++
			}
			if i >= low.len || low[i] == `>` {
				break
			}
			// Attribute name
			for i < low.len && low[i] !in [` `, `\t`, `\r`, `\n`, `\f`, `=`, `/`, `>`] {
				i++
			}
			for i < low.len && low[i] in [` `, `\t`, `\r`, `\n`, `\f`] {
				i++
			}
			if i >= low.len || low[i] != `=` {
				continue
			}
			i++
			for i < low.len && low[i] in [` `, `\t`, `\r`, `\n`, `\f`] {
				i++
			}
			if i >= low.len {
				return false
			}
			q := low[i]
			if q == `"` || q == `'` {
				end := low[i + 1..].index_u8(q)
				if end < 0 {
					return true
				}
				if low[i + 1..i + 1 + end].contains('\\') {
					return true
				}
				i = i + 1 + end + 1
			} else {
				mut end := i
				for end < low.len && low[end] !in [` `, `\t`, `\r`, `\n`, `\f`, `>`] {
					end++
				}
				if low[i..end].contains('\\') {
					return true
				}
				i = end
			}
		}
		pos = if i < low.len { i + 1 } else { low.len }
	}
	return false
}

pub fn sanitize_prompt_assist_svg(raw string) !string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return error('svg payload is empty')
	}
	if trimmed.len > prompt_assist_max_svg_bytes {
		return error('svg exceeds ${prompt_assist_max_svg_bytes} byte limit (got ${trimmed.len})')
	}
	for ch in trimmed.bytes() {
		if ch < 0x20 && ch != `\t` && ch != `\n` && ch != `\r` {
			return error('svg rejected: control byte forbidden')
		}
	}
	low := trimmed.to_lower()
	if !low.starts_with('<svg') || !low.ends_with('</svg>') {
		return error('svg must start with <svg and end with </svg>')
	}
	if svg_count_tag_token(low, '<svg') != 1 || svg_count_tag_token(low, '</svg>') != 1 {
		return error('svg rejected: must contain exactly one <svg> root element')
	}
	bad_tag := svg_find_disallowed_tag(low)
	if bad_tag.len > 0 {
		return error('svg rejected: disallowed element <${bad_tag}>')
	}
	mut scan_low := svg_strip_allowed_xmlns_attr(low, 'xmlns', 'http://www.w3.org/2000/svg')
	scan_low = svg_strip_allowed_xmlns_attr(scan_low, 'xmlns:xlink', 'http://www.w3.org/1999/xlink')
	forbidden := [
		'<script',
		'<foreignobject',
		'<iframe',
		'<object',
		'<embed',
		'<link',
		'<meta',
		'<style',
		'<base',
		'<form',
		'<input',
		'<audio',
		'<video',
		'<animate',
		'<set',
		'<image',
		'<!doctype',
		'<!entity',
		'<?',
		'&#',
		'xml:base',
		'javascript:',
		'vbscript:',
		'data:',
		'http://',
		'https://',
		'file://',
		'ftp://',
		'@import',
		'expression(',
	]
	for tok in forbidden {
		if scan_low.contains(tok) {
			return error('svg rejected: forbidden token ${tok}')
		}
	}
	if svg_strip_text_element_bodies(scan_low).contains('//') {
		return error('svg rejected: forbidden token //')
	}
	if svg_style_has_css_escape(scan_low) {
		return error('svg rejected: CSS backslash escape in attribute forbidden')
	}
	if svg_has_external_url(scan_low) {
		return error('svg rejected: external or invalid url() forbidden')
	}
	if svg_has_event_handler_attr(scan_low) {
		return error('svg rejected: event handler attribute forbidden')
	}
	if svg_has_external_href(scan_low) {
		return error('svg rejected: external or non-fragment href forbidden')
	}
	return svg_ensure_xmlns(trimmed)
}

fn parse_prompt_assist_points(any json2.Any) []PromptAssistPoint {
	if any !is []json2.Any {
		return []PromptAssistPoint{}
	}
	mut out := []PromptAssistPoint{}
	for item in any.as_array() {
		if out.len >= prompt_assist_max_shape_points {
			break
		}
		if item is []json2.Any {
			pa := item.as_array()
			if pa.len >= 2 && infra.json_is_numeric(pa[0]) && infra.json_is_numeric(pa[1]) {
				x := pa_finite_f64(pa[0], -1.0)
				y := pa_finite_f64(pa[1], -1.0)
				if x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0 {
					out << PromptAssistPoint{
						x: x
						y: y
					}
				}
			}
		} else if item is map[string]json2.Any {
			pm := item.as_map()
			x, x_ok := pa_read_unit_opt(pm, 'x')
			y, y_ok := pa_read_unit_opt(pm, 'y')
			if x_ok && y_ok {
				out << PromptAssistPoint{
					x: x
					y: y
				}
			}
		}
	}
	return out
}

fn prompt_assist_polygon_area(pts []PromptAssistPoint) f64 {
	if pts.len < 3 {
		return 0.0
	}
	mut sum := 0.0
	for i := 0; i < pts.len; i++ {
		j := (i + 1) % pts.len
		sum += pts[i].x * pts[j].y - pts[j].x * pts[i].y
	}
	return math.abs(sum) * 0.5
}

pub fn parse_prompt_assist_mask_shapes(any json2.Any) []PromptAssistMaskShape {
	if any !is []json2.Any {
		if any !is json2.Null {
			eprintln('[prompt-assist] mask_shape_dropped reason=not_array len=${any.str().len}')
		}
		return []PromptAssistMaskShape{}
	}
	mut out := []PromptAssistMaskShape{}
	arr := any.as_array()
	for i, item in arr {
		if out.len >= prompt_assist_max_mask_shapes {
			eprintln('[prompt-assist] mask_shape_dropped reason=cap_exceeded remaining=${arr.len - i}')
			break
		}
		if item !is map[string]json2.Any {
			eprintln('[prompt-assist] mask_shape_dropped reason=not_object len=${item.str().len}')
			continue
		}
		sm := item.as_map()
		raw_t := if tv := sm['type'] {
			if tv !is json2.Null { tv.str().trim_space().to_lower() } else { '' }
		} else {
			''
		}
		if raw_t !in prompt_assist_mask_shape_types {
			eprintln('[prompt-assist] mask_shape_dropped reason=invalid_type len=${raw_t.len}')
			continue
		}
		norm_t := if raw_t == 'circle' { 'ellipse' } else { raw_t }
		mut x1 := pa_read_clamped(sm, 'x1', 0.0, 0.0, 1.0)
		mut y1 := pa_read_clamped(sm, 'y1', 0.0, 0.0, 1.0)
		mut x2 := pa_read_clamped(sm, 'x2', 0.0, 0.0, 1.0)
		mut y2 := pa_read_clamped(sm, 'y2', 0.0, 0.0, 1.0)
		if norm_t in ['rect', 'round_rect'] && ('x1' !in sm || 'x2' !in sm)
			&& ('w' in sm || 'width' in sm) {
			bx := pa_read_clamped(sm, 'x', 0.0, 0.0, 1.0)
			by := pa_read_clamped(sm, 'y', 0.0, 0.0, 1.0)
			bw := if 'w' in sm {
				pa_read_clamped(sm, 'w', 0.0, 0.0, 1.0)
			} else {
				pa_read_clamped(sm, 'width', 0.0, 0.0, 1.0)
			}
			bh := if 'h' in sm {
				pa_read_clamped(sm, 'h', 0.0, 0.0, 1.0)
			} else {
				pa_read_clamped(sm, 'height', 0.0, 0.0, 1.0)
			}
			x1 = bx
			y1 = by
			x2 = clamp_f64(bx + bw, 0.0, 1.0)
			y2 = clamp_f64(by + bh, 0.0, 1.0)
		}
		mut cx := pa_read_clamped(sm, 'cx', 0.5, 0.0, 1.0)
		mut cy := pa_read_clamped(sm, 'cy', 0.5, 0.0, 1.0)
		r := if 'r' in sm {
			pa_read_clamped(sm, 'r', 0.0, 0.0, 0.5)
		} else {
			pa_read_clamped(sm, 'radius', 0.0, 0.0, 0.5)
		}
		mut rx := if 'rx' in sm {
			pa_read_clamped(sm, 'rx', 0.0, 0.0, 0.5)
		} else if norm_t == 'ellipse' {
			r
		} else {
			0.0
		}
		mut ry := if 'ry' in sm {
			pa_read_clamped(sm, 'ry', 0.0, 0.0, 0.5)
		} else if norm_t == 'ellipse' {
			r
		} else {
			0.0
		}
		if norm_t == 'ellipse' && rx == 0.0 && ry == 0.0 && 'x1' in sm && 'y1' in sm
			&& 'x2' in sm && 'y2' in sm {
			cx = clamp_f64((x1 + x2) * 0.5, 0.0, 1.0)
			cy = clamp_f64((y1 + y2) * 0.5, 0.0, 1.0)
			rx = clamp_f64(math.abs(x2 - x1) * 0.5, 0.0, 0.5)
			ry = clamp_f64(math.abs(y2 - y1) * 0.5, 0.0, 0.5)
		}
		pts := if pv := sm['points'] {
			parse_prompt_assist_points(pv)
		} else {
			[]PromptAssistPoint{}
		}
		d := if dv := sm['d'] {
			if dv !is json2.Null { sanitize_prompt_assist_path_d(dv.str()) } else { '' }
		} else {
			''
		}
		valid := match norm_t {
			'rect', 'round_rect' { x2 > x1 && y2 > y1 }
			'ellipse' { rx > 0.0 && ry > 0.0 }
			'polygon' { pts.len >= 3 }
			'path' { d.len > 0 }
			else { false }
		}
		if !valid {
			eprintln('[prompt-assist] mask_shape_dropped reason=invalid_geom type=${norm_t} len=${item.str().len}')
			continue
		}
		if norm_t in ['rect', 'round_rect'] && (x2 - x1) * (y2 - y1) >= 0.98 {
			eprintln('[prompt-assist] mask_shape_dropped reason=full_canvas_rect')
			continue
		}
		if norm_t == 'ellipse' && (math.pi * rx * ry >= 0.70 || (2.0 * rx) * (2.0 * ry) >= 0.90) {
			eprintln('[prompt-assist] mask_shape_dropped reason=full_canvas_ellipse')
			continue
		}
		if norm_t == 'polygon' && prompt_assist_polygon_area(pts) >= 0.85 {
			eprintln('[prompt-assist] mask_shape_dropped reason=full_canvas_polygon')
			continue
		}
		out << PromptAssistMaskShape{
			shape_type: norm_t
			x1:         x1
			y1:         y1
			x2:         x2
			y2:         y2
			cx:         cx
			cy:         cy
			rx:         rx
			ry:         ry
			r:          r
			points:     pts
			d:          d
		}
	}
	return out
}

fn parse_prompt_assist_layer_transform(m map[string]json2.Any) PromptAssistLayerTransform {
	src := if tv := m['transform'] {
		if tv is map[string]json2.Any { tv.as_map() } else { m }
	} else {
		m
	}
	flip_h, _ := if v := src['flip_h'] { parse_bool_lenient(v, false) } else { false, false }
	flip_v, _ := if v := src['flip_v'] { parse_bool_lenient(v, false) } else { false, false }
	return PromptAssistLayerTransform{
		scale_x:    pa_read_clamped(src, 'scale_x', 1.0, 0.05, 8.0)
		scale_y:    pa_read_clamped(src, 'scale_y', 1.0, 0.05, 8.0)
		rotate_deg: pa_read_clamped(src, 'rotate_deg', 0.0, -360.0, 360.0)
		skew_x_deg: pa_read_clamped(src, 'skew_x_deg', 0.0, -60.0, 60.0)
		skew_y_deg: pa_read_clamped(src, 'skew_y_deg', 0.0, -60.0, 60.0)
		flip_h:     flip_h
		flip_v:     flip_v
		offset_x:   pa_read_clamped(src, 'offset_x', 0.0, -1.0, 1.0)
		offset_y:   pa_read_clamped(src, 'offset_y', 0.0, -1.0, 1.0)
		anchor_x:   pa_read_clamped(src, 'anchor_x', 0.5, 0.0, 1.0)
		anchor_y:   pa_read_clamped(src, 'anchor_y', 0.5, 0.0, 1.0)
	}
}

fn parse_prompt_assist_layer_adjust(m map[string]json2.Any) PromptAssistLayerAdjust {
	src := if av := m['adjust'] {
		if av is map[string]json2.Any { av.as_map() } else { m }
	} else if av2 := m['adjustments'] {
		if av2 is map[string]json2.Any { av2.as_map() } else { m }
	} else if av3 := m['color'] {
		if av3 is map[string]json2.Any { av3.as_map() } else { m }
	} else {
		m
	}
	return PromptAssistLayerAdjust{
		brightness:    pa_read_clamped(src, 'brightness', 0.0, -1.0, 1.0)
		contrast:      pa_read_clamped(src, 'contrast', 0.0, -1.0, 1.0)
		saturation:    pa_read_clamped(src, 'saturation', 0.0, -1.0, 1.0)
		hue_deg:       pa_read_clamped(src, 'hue_deg', 0.0, -180.0, 180.0)
		exposure:      pa_read_clamped(src, 'exposure', 0.0, -3.0, 3.0)
		gamma:         pa_read_clamped(src, 'gamma', 1.0, 0.2, 5.0)
		blur_px:       pa_read_clamped(src, 'blur_px', 0.0, 0.0, 32.0)
		grayscale:     pa_read_clamped(src, 'grayscale', 0.0, 0.0, 1.0)
		invert_colors: pa_read_clamped(src, 'invert_colors', 0.0, 0.0, 1.0)
	}
}

fn parse_prompt_assist_vector_shapes(any json2.Any) []PromptAssistVectorShape {
	if any !is []json2.Any {
		if any !is json2.Null {
			eprintln('[prompt-assist] vector_shape_dropped reason=not_array len=${any.str().len}')
		}
		return []PromptAssistVectorShape{}
	}
	mut out := []PromptAssistVectorShape{}
	arr := any.as_array()
	for i, item in arr {
		if out.len >= prompt_assist_max_vector_shapes {
			eprintln('[prompt-assist] vector_shape_dropped reason=cap_exceeded remaining=${arr.len - i}')
			break
		}
		if item !is map[string]json2.Any {
			eprintln('[prompt-assist] vector_shape_dropped reason=not_object len=${item.str().len}')
			continue
		}
		sm := item.as_map()
		raw_t := if tv := sm['type'] {
			if tv !is json2.Null { tv.str().trim_space().to_lower() } else { '' }
		} else {
			''
		}
		if raw_t !in prompt_assist_vector_shape_types {
			eprintln('[prompt-assist] vector_shape_dropped reason=invalid_type len=${raw_t.len}')
			continue
		}
		fill := if fv := sm['fill'] {
			if fv !is json2.Null { validate_prompt_assist_css_color(fv.str()) } else { '' }
		} else {
			''
		}
		stroke := if sv := sm['stroke'] {
			if sv !is json2.Null { validate_prompt_assist_css_color(sv.str()) } else { '' }
		} else {
			''
		}
		pts := if pv := sm['points'] {
			parse_prompt_assist_points(pv)
		} else {
			[]PromptAssistPoint{}
		}
		d := if dv := sm['d'] {
			if dv !is json2.Null { sanitize_prompt_assist_path_d(dv.str()) } else { '' }
		} else {
			''
		}
		text := if tx := sm['text'] {
			if tx !is json2.Null {
				utf8_truncate_bytes(tx.str().trim_space(), prompt_assist_max_shape_text_len)
			} else {
				''
			}
		} else {
			''
		}
		ff := if fv := sm['font_family'] {
			if fv !is json2.Null {
				normalize_prompt_assist_font_family(fv.str())
			} else {
				'sans-serif'
			}
		} else {
			'sans-serif'
		}
		mut vx1 := pa_read_clamped(sm, 'x1', 0.0, 0.0, 1.0)
		mut vy1 := pa_read_clamped(sm, 'y1', 0.0, 0.0, 1.0)
		if raw_t == 'text' {
			if 'x1' !in sm {
				vx1 = pa_read_clamped(sm, 'x', vx1, 0.0, 1.0)
			}
			if 'y1' !in sm {
				vy1 = pa_read_clamped(sm, 'y', vy1, 0.0, 1.0)
			}
		}
		out << PromptAssistVectorShape{
			shape_type:   raw_t
			x1:           vx1
			y1:           vy1
			x2:           pa_read_clamped(sm, 'x2', 0.0, 0.0, 1.0)
			y2:           pa_read_clamped(sm, 'y2', 0.0, 0.0, 1.0)
			cx:           pa_read_clamped(sm, 'cx', 0.0, 0.0, 1.0)
			cy:           pa_read_clamped(sm, 'cy', 0.0, 0.0, 1.0)
			rx:           pa_read_clamped(sm, 'rx', 0.0, 0.0, 1.0)
			ry:           pa_read_clamped(sm, 'ry', 0.0, 0.0, 1.0)
			r:            pa_read_clamped(sm, 'r', 0.0, 0.0, 0.5)
			points:       pts
			d:            d
			fill:         fill
			stroke:       stroke
			stroke_width: pa_read_clamped(sm, 'stroke_width', 0.0, 0.0, 64.0)
			opacity:      pa_read_clamped(sm, 'opacity', 1.0, 0.0, 1.0)
			text:         text
			font_size:    pa_read_clamped(sm, 'font_size', 24.0, 6.0, 256.0)
			font_family:  ff
		}
	}
	return out
}

fn format_points_json(pts []PromptAssistPoint) string {
	mut items := []string{cap: pts.len}
	for p in pts {
		items << '[${p.x:.4f},${p.y:.4f}]'
	}
	return '[${items.join(',')}]'
}

fn format_mask_shapes_json(shapes []PromptAssistMaskShape) string {
	mut items := []string{cap: shapes.len}
	for s in shapes {
		mut sb := strings.new_builder(96)
		sb.write_string('{"type":${wire.jstr(s.shape_type)}')
		match s.shape_type {
			'rect' {
				sb.write_string(',"x1":${s.x1:.4f},"y1":${s.y1:.4f},"x2":${s.x2:.4f},"y2":${s.y2:.4f}')
			}
			'round_rect' {
				sb.write_string(',"x1":${s.x1:.4f},"y1":${s.y1:.4f},"x2":${s.x2:.4f},"y2":${s.y2:.4f},"r":${s.r:.4f}')
			}
			'ellipse' {
				sb.write_string(',"cx":${s.cx:.4f},"cy":${s.cy:.4f},"rx":${s.rx:.4f},"ry":${s.ry:.4f}')
			}
			'polygon' {
				sb.write_string(',"points":${format_points_json(s.points)}')
			}
			'path' {
				sb.write_string(',"d":${wire.jstr(s.d)}')
			}
			else {}
		}
		sb.write_u8(`}`)
		items << sb.str()
	}
	return items.join(',')
}

fn format_vector_shapes_json(shapes []PromptAssistVectorShape) string {
	mut items := []string{cap: shapes.len}
	for s in shapes {
		mut sb := strings.new_builder(128)
		sb.write_string('{"type":${wire.jstr(s.shape_type)}')
		match s.shape_type {
			'rect', 'line' {
				sb.write_string(',"x1":${s.x1:.4f},"y1":${s.y1:.4f},"x2":${s.x2:.4f},"y2":${s.y2:.4f}')
			}
			'round_rect' {
				sb.write_string(',"x1":${s.x1:.4f},"y1":${s.y1:.4f},"x2":${s.x2:.4f},"y2":${s.y2:.4f},"r":${s.r:.4f}')
			}
			'ellipse' {
				sb.write_string(',"cx":${s.cx:.4f},"cy":${s.cy:.4f},"rx":${s.rx:.4f},"ry":${s.ry:.4f}')
			}
			'polygon', 'polyline' {
				sb.write_string(',"points":${format_points_json(s.points)}')
			}
			'path' {
				sb.write_string(',"d":${wire.jstr(s.d)}')
			}
			'text' {
				sb.write_string(',"x1":${s.x1:.4f},"y1":${s.y1:.4f},"text":${wire.jstr(s.text)},"font_size":${s.font_size:.1f},"font_family":${wire.jstr(s.font_family)}')
			}
			else {}
		}
		if s.fill.len > 0 {
			sb.write_string(',"fill":${wire.jstr(s.fill)}')
		}
		if s.stroke.len > 0 {
			sb.write_string(',"stroke":${wire.jstr(s.stroke)},"stroke_width":${s.stroke_width:.2f}')
		}
		sb.write_string(',"opacity":${s.opacity:.2f}}')
		items << sb.str()
	}
	return items.join(',')
}

fn has_non_default_transform(t &PromptAssistLayerTransform) bool {
	return t.scale_x != 1.0 || t.scale_y != 1.0 || t.rotate_deg != 0.0 || t.skew_x_deg != 0.0
		|| t.skew_y_deg != 0.0 || t.flip_h || t.flip_v || t.offset_x != 0.0 || t.offset_y != 0.0
		|| t.anchor_x != 0.5 || t.anchor_y != 0.5
}

fn has_non_default_adjust(a &PromptAssistLayerAdjust) bool {
	return a.brightness != 0.0 || a.contrast != 0.0 || a.saturation != 0.0 || a.hue_deg != 0.0
		|| a.exposure != 0.0 || a.gamma != 1.0 || a.blur_px != 0.0 || a.grayscale != 0.0
		|| a.invert_colors != 0.0
}

fn format_layer_transform_json(t &PromptAssistLayerTransform) string {
	return '{"scale_x":${t.scale_x:.3f},"scale_y":${t.scale_y:.3f},"rotate_deg":${t.rotate_deg:.2f},"skew_x_deg":${t.skew_x_deg:.2f},"skew_y_deg":${t.skew_y_deg:.2f},"flip_h":${t.flip_h},"flip_v":${t.flip_v},"offset_x":${t.offset_x:.4f},"offset_y":${t.offset_y:.4f},"anchor_x":${t.anchor_x:.3f},"anchor_y":${t.anchor_y:.3f}}'
}

fn format_layer_adjust_json(a &PromptAssistLayerAdjust) string {
	return '{"brightness":${a.brightness:.3f},"contrast":${a.contrast:.3f},"saturation":${a.saturation:.3f},"hue_deg":${a.hue_deg:.2f},"exposure":${a.exposure:.3f},"gamma":${a.gamma:.3f},"blur_px":${a.blur_px:.2f},"grayscale":${a.grayscale:.3f},"invert_colors":${a.invert_colors:.3f}}'
}

pub fn parse_comp_ops_and_layers(dm map[string]json2.Any) []PromptAssistCompositeOp {
	mut out := []PromptAssistCompositeOp{}
	if cov := dm['composite_ops'] {
		out << parse_raw_composite_ops(cov)
	}
	if lv := dm['layers'] {
		for op in parse_raw_composite_ops(lv) {
			if out.len >= prompt_assist_max_layers {
				eprintln('[prompt-assist] composite_op_dropped reason=layers_merge_cap_exceeded')
				break
			}
			out << op
		}
	}
	return out
}

fn parse_top_mask_shapes(dm map[string]json2.Any) []PromptAssistMaskShape {
	if mv := dm['mask_shapes'] {
		return parse_prompt_assist_mask_shapes(mv)
	}
	return []PromptAssistMaskShape{}
}

fn parse_skip_diffusion(dm map[string]json2.Any) bool {
	if sv := dm['skip_diffusion'] {
		if sv !is json2.Null {
			v, _ := parse_bool_lenient(sv, false)
			return v
		}
	}
	return false
}

fn build_lifo_closers(stack []u8) string {
	mut out := []u8{cap: stack.len}
	for i := stack.len - 1; i >= 0; i-- {
		out << if stack[i] == `{` { u8(`}`) } else { u8(`]`) }
	}
	return out.bytestr()
}

fn is_viable_repaired_plan(decoded json2.Any) bool {
	if decoded !is map[string]json2.Any {
		return false
	}
	m := decoded.as_map()
	if pv := m['prompt'] {
		if pv is string && pv.trim_space().len > 0 {
			return true
		}
	}
	for k in ['composite_ops', 'layers', 'editor_ops', 'regions', 'mask_shapes'] {
		if av := m[k] {
			if av is []json2.Any && av.len > 0 {
				return true
			}
		}
	}
	return false
}

struct JsonRepairCut {
	pos   int
	stack []u8
}

pub fn repair_truncated_llm_json_object(raw string) ?string {
	cleaned := strip_think_and_fences(raw)
	start := cleaned.index('{') or { return none }
	src := cleaned[start..]
	mut in_str := false
	mut escaped := false
	mut stack := []u8{}
	mut cuts := []JsonRepairCut{}
	for i := 0; i < src.len; i++ {
		ch := src[i]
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
		} else if ch == `{` || ch == `[` {
			stack << ch
		} else if ch == `}` || ch == `]` {
			if stack.len == 0 {
				return none
			}
			expected := if ch == `}` { u8(`{`) } else { u8(`[`) }
			if stack[stack.len - 1] != expected {
				return none
			}
			stack.delete_last()
			if stack.len == 0 {
				return none
			}
		} else if ch == `,` && stack.len > 0 {
			cuts << JsonRepairCut{
				pos:   i
				stack: stack.clone()
			}
		}
	}
	if stack.len == 0 && !in_str {
		return none
	}
	mut cands := []string{}
	if in_str && stack.len > 0 {
		mut tail := src
		if escaped && tail.len > 0 {
			tail = tail[..tail.len - 1]
		}
		tail = strip_incomplete_unicode_escape(tail)
		cands << sanitize_llm_json_object(tail) + '"' + build_lifo_closers(stack)
	}
	mut tried := 0
	for i := cuts.len - 1; i >= 0 && tried < 64; i-- {
		c := cuts[i]
		cands << sanitize_llm_json_object(src[..c.pos]) + build_lifo_closers(c.stack)
		tried++
	}
	for cand in cands {
		if decoded := json2.decode[json2.Any](cand) {
			if is_viable_repaired_plan(decoded) {
				return cand
			}
		}
	}
	return none
}

fn strip_incomplete_unicode_escape(s string) string {
	// Check if s ends with unescaped \u followed by 0..3 hex digits.
	max_lookback := if s.len < 5 { s.len } else { 5 }
	for back := 2; back <= max_lookback; back++ {
		idx := s.len - back
		if s[idx] == `\\` && idx + 1 < s.len && s[idx + 1] == `u` {
			// Count preceding backslashes to ensure \u is not escaped (\\u).
			mut bs := 0
			for p := idx - 1; p >= 0 && s[p] == `\\`; p-- {
				bs++
			}
			if bs % 2 == 1 {
				return s
			}
			mut all_hex := true
			for j := idx + 2; j < s.len; j++ {
				ch := s[j]
				is_hex := (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)
					|| (ch >= `A` && ch <= `F`)
				if !is_hex {
					all_hex = false
					break
				}
			}
			if all_hex && s.len - (idx + 2) < 4 {
				return s[..idx]
			}
			return s
		}
	}
	return s
}

pub fn utf8_truncate_bytes(s string, max_bytes int) string {
	if max_bytes <= 0 {
		return ''
	}
	if s.len <= max_bytes {
		return s
	}
	mut cut := max_bytes
	for cut > 0 && (s[cut] & 0xc0) == 0x80 {
		cut--
	}
	return s[..cut]
}

fn try_repair_prompt_assist_responses(action string, retry_raw string, first_raw string, fallback_prompt string, fallback_neg string, ctx &PromptAssistModelContext, retry_rev &PromptAssistReviewCtx, first_rev &PromptAssistReviewCtx) ?string {
	if retry_raw.len > 0 {
		if rep := repair_truncated_llm_json_object(retry_raw) {
			eprintln('[prompt-assist] repaired_truncated_json action=${action} orig_len=${retry_raw.len} source=retry')
			ok, out := format_prompt_assist_response_typed(action, rep, fallback_prompt,
				fallback_neg, ctx, retry_rev)
			if ok {
				return out
			}
		}
	}
	if first_raw.len > 0 {
		if rep := repair_truncated_llm_json_object(first_raw) {
			eprintln('[prompt-assist] repaired_truncated_json action=${action} orig_len=${first_raw.len} source=attempt1')
			ok, out := format_prompt_assist_response_typed(action, rep, fallback_prompt,
				fallback_neg, ctx, first_rev)
			if ok {
				return out
			}
		}
	}
	return none
}
