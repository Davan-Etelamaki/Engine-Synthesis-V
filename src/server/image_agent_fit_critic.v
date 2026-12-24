// Deterministic 0-100 Visual Fit Critic, semantic layer role inference,
// strict 1-to-1 feature metrology gate, and 5-slot channel-dominant
// diagnostic severity heatmap for the image edit agent.
module server

import json2
import math

enum AgentLayerRole {
	background
	subject
	overlay
	text
	mask
	adjustment
}

enum AgentMetrologyStatus {
	pass
	fail
	unchecked
}

enum AgentSeveritySlot {
	ok
	info
	bridge
	warning
	critical
}

struct AgentFitCheck {
pub:
	name   string
	passed bool
	score  int
	weight int
	detail string
}

struct AgentFitFix {
pub:
	check      string
	severity   string // 'info' | 'warning' | 'critical'
	target_id  string
	suggestion string
}

struct AgentFitCriticReport {
pub:
	score  int
	checks []AgentFitCheck
	fixes  []AgentFitFix
}

struct AgentMetrologyRequirement {
pub:
	id      string
	label   string
	x0      f64
	y0      f64
	x1      f64
	y1      f64
	min_iou f64 = 0.25
}

struct AgentDetectedRegion {
pub:
	id string
	x0 f64
	y0 f64
	x1 f64
	y1 f64
}

struct AgentMetrologyMatch {
pub:
	requirement_id string
	matched_id     string
	status         AgentMetrologyStatus
	iou            f64
}

struct AgentMetrologyReport {
pub:
	all_passed bool
	passed     int
	failed     int
	unchecked  int
	matches    []AgentMetrologyMatch
}

fn (r AgentLayerRole) str() string {
	return match r {
		.background { 'background' }
		.subject { 'subject' }
		.overlay { 'overlay' }
		.text { 'text' }
		.mask { 'mask' }
		.adjustment { 'adjustment' }
	}
}

fn infer_agent_layer_role(layer &ImageAgentClientLayer, canvas_w int, canvas_h int) AgentLayerRole {
	kind_low := layer.kind.trim_space().to_lower()
	name_low := layer.name.trim_space().to_lower()
	if layer.is_base_mask || kind_low == 'mask' || name_low.contains('mask') {
		return .mask
	}
	if kind_low == 'text' || name_low.contains('text') || name_low.contains('title')
		|| name_low.contains('headline') || name_low.contains('caption') {
		return .text
	}
	if kind_low == 'adjustment' || kind_low == 'filter' || name_low.contains('adjust')
		|| name_low.contains('grade') || name_low.contains('tone') || name_low.contains('lut') {
		return .adjustment
	}
	if layer.is_base || name_low.contains('background') || name_low == 'bg' {
		return .background
	}
	if kind_low == 'svg' || kind_low == 'vector' || name_low.contains('overlay')
		|| name_low.contains('logo') || name_low.contains('badge') || name_low.contains('cta')
		|| name_low.contains('watermark') || name_low.contains('frame') {
		return .overlay
	}
	if canvas_w > 0 && canvas_h > 0 && layer.width > 0 && layer.height > 0 {
		area_ratio := (f64(layer.width) * f64(layer.height)) / (f64(canvas_w) * f64(canvas_h))
		if area_ratio >= 0.85 {
			return .background
		}
	}
	return .subject
}

fn parse_client_layers_structs(client_layers_json string) []ImageAgentClientLayer {
	raw := client_layers_json.trim_space()
	if raw.len < 2 || raw == '[]' {
		return []ImageAgentClientLayer{}
	}
	dec := json2.decode[json2.Any](raw) or { return []ImageAgentClientLayer{} }
	if dec !is []json2.Any {
		return []ImageAgentClientLayer{}
	}
	arr := dec.as_array()
	mut out := []ImageAgentClientLayer{cap: arr.len}
	for item in arr {
		if item is map[string]json2.Any {
			out << parse_single_agent_client_layer(item.as_map())
		}
	}
	return out
}

fn format_semantic_layer_stack_summary(layers []ImageAgentClientLayer, canvas_w int, canvas_h int) string {
	if layers.len == 0 {
		return ''
	}
	mut parts := []string{cap: layers.len}
	for l in layers {
		role := infer_agent_layer_role(&l, canvas_w, canvas_h)
		vis := if l.visible { 'vis' } else { 'hid' }
		id_str := if l.id.len > 0 { l.id } else { 'L?' }
		name_str := if l.name.len > 0 { l.name } else { role.str() }
		parts << '${id_str}[role=${role.str()}]:${name_str}(${vis})'
	}
	return parts.join(', ')
}

fn agent_region_iou(ax0 f64, ay0 f64, ax1 f64, ay1 f64, bx0 f64, by0 f64, bx1 f64, by1 f64) f64 {
	ix0 := math.max(math.min(ax0, ax1), math.min(bx0, bx1))
	iy0 := math.max(math.min(ay0, ay1), math.min(by0, by1))
	ix1 := math.min(math.max(ax0, ax1), math.max(bx0, bx1))
	iy1 := math.min(math.max(ay0, ay1), math.max(by0, by1))
	iw := math.max(0.0, ix1 - ix0)
	ih := math.max(0.0, iy1 - iy0)
	inter := iw * ih
	if inter <= 0.0 {
		return 0.0
	}
	area_a := math.abs(ax1 - ax0) * math.abs(ay1 - ay0)
	area_b := math.abs(bx1 - bx0) * math.abs(by1 - by0)
	union_area := area_a + area_b - inter
	if union_area <= 0.0 {
		return 0.0
	}
	return inter / union_area
}

// Deterministic 0-100 Visual Fit Critic scoring contrast/dynamic range, clipping,
// color balance, bounds/margins, and alignment/overlap, emitting actionable fixes[].
fn evaluate_agent_visual_fit(rgba []u8, w int, h int, layers []ImageAgentClientLayer, regions []PromptAssistRegion) AgentFitCriticReport {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return AgentFitCriticReport{
			score:  0
			checks: [
				AgentFitCheck{
					name:   'valid_canvas'
					passed: false
					score:  0
					weight: 100
					detail: 'no valid image pixels'
				},
			]
			fixes:  [
				AgentFitFix{
					check:      'valid_canvas'
					severity:   'critical'
					target_id:  'canvas'
					suggestion: 'Provide a valid non-empty RGBA image before running visual fit critique.'
				},
			]
		}
	}
	total_px := w * h
	mut luma_sum := 0.0
	mut luma_sq_sum := 0.0
	mut sum_r := 0.0
	mut sum_g := 0.0
	mut sum_b := 0.0
	mut shadows_clipped := 0
	mut highlights_clipped := 0
	for i := 0; i < total_px; i++ {
		idx := i * 4
		r := f64(rgba[idx])
		g := f64(rgba[idx + 1])
		b := f64(rgba[idx + 2])
		l := 0.2126 * r + 0.7152 * g + 0.0722 * b
		luma_sum += l
		luma_sq_sum += l * l
		if l <= 4.0 {
			shadows_clipped++
		}
		if l >= 251.0 {
			highlights_clipped++
		}
		sum_r += r
		sum_g += g
		sum_b += b
	}
	n := f64(total_px)
	mean_l := luma_sum / n
	std_l := math.sqrt(math.max(0.0, (luma_sq_sum / n) - (mean_l * mean_l)))
	sh_pct := (f64(shadows_clipped) * 100.0) / n
	hi_pct := (f64(highlights_clipped) * 100.0) / n
	mr := sum_r / (n * 255.0)
	mg := sum_g / (n * 255.0)
	mb := sum_b / (n * 255.0)
	neutral := (mr + mg + mb) / 3.0
	max_cast := math.max(math.abs(mr - neutral), math.max(math.abs(mg - neutral), math.abs(mb -
		neutral)))

	mut checks := []AgentFitCheck{cap: 5}
	mut fixes := []AgentFitFix{}

	// 1. Contrast / dynamic range (weight 25)
	contrast_ok := std_l >= 18.0
	contrast_score := if std_l >= 32.0 {
		25
	} else if std_l >= 18.0 {
		20
	} else if std_l >= 8.0 {
		10
	} else {
		0
	}
	checks << AgentFitCheck{
		name:   'contrast'
		passed: contrast_ok
		score:  contrast_score
		weight: 25
		detail: 'luma_std=${std_l:.1f}'
	}
	if !contrast_ok {
		fixes << AgentFitFix{
			check:      'contrast'
			severity:   if std_l < 8.0 { 'critical' } else { 'warning' }
			target_id:  'canvas'
			suggestion: 'Increase tonal contrast (tone.levels or tone.curves) to avoid flat/muddy output.'
		}
	}

	// 2. Clipping / exposure (weight 25)
	clip_ok := hi_pct <= 3.0 && sh_pct <= 8.0
	mut clip_score := 25
	if hi_pct > 3.0 {
		clip_score -= if hi_pct > 12.0 { 15 } else { 8 }
	}
	if sh_pct > 8.0 {
		clip_score -= if sh_pct > 25.0 { 15 } else { 7 }
	}
	if clip_score < 0 {
		clip_score = 0
	}
	checks << AgentFitCheck{
		name:   'clipping'
		passed: clip_ok
		score:  clip_score
		weight: 25
		detail: 'shadows=${sh_pct:.1f}%,highlights=${hi_pct:.1f}%'
	}
	if hi_pct > 3.0 {
		fixes << AgentFitFix{
			check:      'clipping'
			severity:   'info'
			target_id:  'canvas'
			suggestion: 'Recover blown highlights (${hi_pct:.1f}% clipped) via negative exposure or levels white-point adjustment.'
		}
	}
	if sh_pct > 8.0 {
		fixes << AgentFitFix{
			check:      'clipping'
			severity:   'info'
			target_id:  'canvas'
			suggestion: 'Lift crushed shadows (${sh_pct:.1f}% clipped) via gamma > 1.0 or positive shadow lift.'
		}
	}

	// 3. Color balance / cast (weight 15)
	cast_ok := max_cast <= 0.14
	cast_score := if cast_ok {
		15
	} else if max_cast <= 0.22 {
		8
	} else {
		2
	}
	checks << AgentFitCheck{
		name:   'color_balance'
		passed: cast_ok
		score:  cast_score
		weight: 15
		detail: 'max_cast=${max_cast:.3f}'
	}
	if !cast_ok {
		fixes << AgentFitFix{
			check:      'color_balance'
			severity:   'info'
			target_id:  'canvas'
			suggestion: 'Correct strong color cast (${max_cast:.2f}) using white-balance or color-channel adjustment.'
		}
	}

	// 4 & 5. Bounds & Layout alignment (only evaluated when regions are provided;
	// omit and rescale when regions.len == 0 instead of awarding 35 free points).
	if regions.len > 0 {
		mut bounds_issues := 0
		mut cramped_issues := 0
		for reg in regions {
			if reg.x1 < 0.0 || reg.y1 < 0.0 || reg.x2 > 1.0 || reg.y2 > 1.0 || reg.x2 <= reg.x1
				|| reg.y2 <= reg.y1 {
				bounds_issues++
				fixes << AgentFitFix{
					check:      'bounds'
					severity:   'critical'
					target_id:  reg.label
					suggestion: 'Clamp region ${reg.label} inside normalized [0,1] bounds with positive area.'
				}
			} else {
				area := (reg.x2 - reg.x1) * (reg.y2 - reg.y1)
				if area < 0.80 && (reg.x1 < 0.02 || reg.y1 < 0.02 || reg.x2 > 0.98 || reg.y2 > 0.98) {
					cramped_issues++
					fixes << AgentFitFix{
						check:      'bounds'
						severity:   'info'
						target_id:  reg.label
						suggestion: 'Add >=2% edge breathing margin around ${reg.label} to prevent visual edge-clipping.'
					}
				}
			}
		}
		bounds_ok := bounds_issues == 0 && cramped_issues == 0
		mut bounds_score := 20 - bounds_issues * 10 - cramped_issues * 4
		if bounds_score < 0 {
			bounds_score = 0
		}
		checks << AgentFitCheck{
			name:   'bounds'
			passed: bounds_ok
			score:  bounds_score
			weight: 20
			detail: 'oob=${bounds_issues},cramped=${cramped_issues}'
		}

		mut overlap_issues := 0
		for i := 0; i < regions.len; i++ {
			for j := i + 1; j < regions.len; j++ {
				iou := agent_region_iou(regions[i].x1, regions[i].y1, regions[i].x2,
					regions[i].y2, regions[j].x1, regions[j].y1, regions[j].x2, regions[j].y2)
				if iou > 0.50 {
					overlap_issues++
					fixes << AgentFitFix{
						check:      'alignment'
						severity:   'warning'
						target_id:  '${regions[i].label},${regions[j].label}'
						suggestion: 'Resolve heavy overlap (IoU=${iou:.2f}) between ${regions[i].label} and ${regions[j].label}.'
					}
				}
			}
		}
		mut hidden_text_overlays := 0
		for l in layers {
			role := infer_agent_layer_role(&l, w, h)
			if !l.visible && (role == .text || role == .overlay) {
				hidden_text_overlays++
			}
		}
		align_ok := overlap_issues == 0
		mut align_score := 15 - overlap_issues * 6 - (if hidden_text_overlays > 0 { 2 } else { 0 })
		if align_score < 0 {
			align_score = 0
		}
		checks << AgentFitCheck{
			name:   'alignment'
			passed: align_ok
			score:  align_score
			weight: 15
			detail: 'overlaps=${overlap_issues},hidden_overlays=${hidden_text_overlays}'
		}
	}

	mut raw_score := 0
	mut total_weight := 0
	for c in checks {
		raw_score += c.score
		total_weight += c.weight
	}
	mut total_score := if total_weight > 0 {
		int(math.round(f64(raw_score) * 100.0 / f64(total_weight)))
	} else {
		0
	}
	if total_score < 0 {
		total_score = 0
	} else if total_score > 100 {
		total_score = 100
	}
	return AgentFitCriticReport{
		score:  total_score
		checks: checks
		fixes:  fixes
	}
}

fn (r &AgentFitCriticReport) to_json() string {
	mut c_rows := []string{cap: r.checks.len}
	for c in r.checks {
		c_rows << '{"name":${jstr(c.name)},"passed":${c.passed},"score":${c.score},"weight":${c.weight},"detail":${jstr(c.detail)}}'
	}
	mut f_rows := []string{cap: r.fixes.len}
	for f in r.fixes {
		f_rows << '{"check":${jstr(f.check)},"severity":${jstr(f.severity)},"target_id":${jstr(f.target_id)},"suggestion":${jstr(f.suggestion)}}'
	}
	return '{"score":${r.score},"checks":[${c_rows.join(',')}],"fixes":[${f_rows.join(',')}]}'
}

// Strict 1-to-1 Feature Metrology Gate: each detected region can satisfy at most
// ONE requirement (prevents two requested edits from matching the same changed region).
fn evaluate_feature_metrology_1to1(reqs []AgentMetrologyRequirement, detected []AgentDetectedRegion) AgentMetrologyReport {
	if reqs.len == 0 {
		return AgentMetrologyReport{
			all_passed: true
		}
	}
	if detected.len == 0 {
		mut matches := []AgentMetrologyMatch{cap: reqs.len}
		for req in reqs {
			matches << AgentMetrologyMatch{
				requirement_id: req.id
				status:         .unchecked
			}
		}
		return AgentMetrologyReport{
			all_passed: false
			unchecked:  reqs.len
			matches:    matches
		}
	}
	mut used_det := []bool{len: detected.len}
	mut matches := []AgentMetrologyMatch{cap: reqs.len}
	mut passed := 0
	mut failed := 0
	for req in reqs {
		mut best_idx := -1
		mut best_iou := -1.0
		for j, det in detected {
			if used_det[j] {
				continue
			}
			iou := agent_region_iou(req.x0, req.y0, req.x1, req.y1, det.x0, det.y0, det.x1,
				det.y1)
			if iou > best_iou {
				best_iou = iou
				best_idx = j
			}
		}
		min_req_iou := if req.min_iou > 0.0 { req.min_iou } else { 0.25 }
		if best_idx >= 0 && best_iou >= min_req_iou {
			used_det[best_idx] = true
			passed++
			matches << AgentMetrologyMatch{
				requirement_id: req.id
				matched_id:     detected[best_idx].id
				status:         .pass
				iou:            best_iou
			}
		} else {
			failed++
			matches << AgentMetrologyMatch{
				requirement_id: req.id
				status:         .fail
				iou:            if best_iou > 0.0 { best_iou } else { 0.0 }
			}
		}
	}
	return AgentMetrologyReport{
		all_passed: failed == 0 && passed == reqs.len
		passed:     passed
		failed:     failed
		matches:    matches
	}
}

// 5-slot channel-dominant diagnostic severity palette for VLM-legible overlays.
fn agent_severity_palette_rgb(slot AgentSeveritySlot) (u8, u8, u8) {
	return match slot {
		.ok { u8(32), u8(200), u8(96) }
		.info { u8(48), u8(144), u8(240) }
		.bridge { u8(168), u8(88), u8(240) }
		.warning { u8(240), u8(184), u8(32) }
		.critical { u8(240), u8(40), u8(48) }
	}
}

fn classify_pixel_severity_slot(linf int, outside_mask bool) AgentSeveritySlot {
	if outside_mask && linf > image_agent_diff_linf_threshold {
		return if linf > 80 { .critical } else { .warning }
	}
	if linf <= 8 {
		return .ok
	}
	if linf <= image_agent_diff_linf_threshold {
		return .info
	}
	if linf <= 72 {
		return .bridge
	}
	if linf <= 140 {
		return .warning
	}
	return .critical
}

fn render_agent_severity_heatmap_rgba(before_rgba []u8, after_rgba []u8, mask_rgba []u8, w int, h int) ([]u8, [5]int) {
	mut counts := [5]int{}
	if w <= 0 || h <= 0 {
		return []u8{}, counts
	}
	expected := w * h * 4
	if before_rgba.len < expected || after_rgba.len < expected {
		return []u8{}, counts
	}
	has_mask := mask_rgba.len >= expected
	mut out := []u8{len: expected}
	total_px := w * h
	for i := 0; i < total_px; i++ {
		idx := i * 4
		dr := int(after_rgba[idx]) - int(before_rgba[idx])
		dg := int(after_rgba[idx + 1]) - int(before_rgba[idx + 1])
		db := int(after_rgba[idx + 2]) - int(before_rgba[idx + 2])
		da := int(after_rgba[idx + 3]) - int(before_rgba[idx + 3])
		adr := if dr < 0 { -dr } else { dr }
		adg := if dg < 0 { -dg } else { dg }
		adb := if db < 0 { -db } else { db }
		ada := if da < 0 { -da } else { da }
		mut linf := if adr >= adg { adr } else { adg }
		if adb > linf {
			linf = adb
		}
		if ada > linf {
			linf = ada
		}
		outside_mask := has_mask && mask_rgba[idx] < 128
		slot := classify_pixel_severity_slot(linf, outside_mask)
		counts[int(slot)]++
		pr, pg, pb := agent_severity_palette_rgb(slot)
		out[idx] = pr
		out[idx + 1] = pg
		out[idx + 2] = pb
		out[idx + 3] = 255
	}
	return out, counts
}
